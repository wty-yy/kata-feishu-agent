"""Slash command parser and dispatcher for Feishu chat sessions."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Literal

from feishu_agent.agy.conversations import LocalConversationsService
from feishu_agent.agy.runtime_info import (
    DEFAULT_ACCOUNT_SETTING_KEY,
    AgyRuntimeInfoService,
    AvailableModel,
    EffectiveAccountInfo,
    format_iso_local,
)
from feishu_agent.agy.swarm import SwarmInspectorService, SwarmSnapshot
from feishu_agent.config import (
    GroupPolicyConfig,
    Settings,
    build_effective_permissions,
    normalize_group_session_scope,
    validate_group_allowed_paths,
)
from feishu_agent.exceptions import ApprovalError, FeishuAgentError
from feishu_agent.feishu.cards import (
    build_accounts_card,
    build_all_usage_card,
    build_approval_resolved_card,
    build_batch_approval_resolved_card,
    build_command_menu_card,
    build_context_card,
    build_error_card,
    build_goal_list_card,
    build_group_members_card,
    build_group_policy_card,
    build_help_card,
    build_info_card,
    build_managed_groups_card,
    build_member_role_card,
    build_models_card,
    build_queue_list_card,
    build_status_card,
    build_swarm_board_card,
    build_swarm_list_card,
    build_swarm_posts_card,
    build_usage_card,
    format_file_scope_badge,
    format_role_name,
    format_session_scope_badge,
    mask_open_id,
)
from feishu_agent.goals import (
    DEFAULT_GOAL_INTERVAL_SECONDS,
    format_duration_cn,
    parse_duration_seconds,
    parse_schedule_run_at,
    resolve_goal_model_alias,
)
from feishu_agent.models import (
    CAPABILITY_FIELDS,
    ChatSession,
    EffectivePermissions,
    GoalTask,
    MemberRole,
    PendingApproval,
)
from feishu_agent.storage.store import StateStore, iso_utc, utc_now

CAPABILITY_ALIASES: dict[str, str] = {
    "chat": "can_chat",
    "can_chat": "can_chat",
    "files": "can_use_local_files",
    "file": "can_use_local_files",
    "local_files": "can_use_local_files",
    "can_use_local_files": "can_use_local_files",
    "cmd": "can_run_commands",
    "command": "can_run_commands",
    "commands": "can_run_commands",
    "shell": "can_run_commands",
    "can_run_commands": "can_run_commands",
    "docs": "can_access_feishu_docs",
    "doc": "can_access_feishu_docs",
    "docs_read": "can_access_feishu_docs",
    "can_access_feishu_docs": "can_access_feishu_docs",
    "docs_write": "can_write_feishu_docs",
    "doc_write": "can_write_feishu_docs",
    "write_docs": "can_write_feishu_docs",
    "can_write_feishu_docs": "can_write_feishu_docs",
    "local_conv": "can_use_local_conversations",
    "conv": "can_use_local_conversations",
    "convs": "can_use_local_conversations",
    "can_use_local_conversations": "can_use_local_conversations",
    "goals": "can_manage_goals",
    "goal": "can_manage_goals",
    "can_manage_goals": "can_manage_goals",
    "swarm": "can_use_swarm",
    "can_use_swarm": "can_use_swarm",
    "admin_cmd": "can_admin_commands",
    "admin_commands": "can_admin_commands",
    "can_admin_commands": "can_admin_commands",
}

ROLE_ALIASES: dict[str, MemberRole] = {
    "admin": "admin",
    "管理员": "admin",
    "trusted_member": "trusted_member",
    "trusted": "trusted_member",
    "信任成员": "trusted_member",
    "信任": "trusted_member",
    "member": "member",
    "普通成员": "member",
    "成员": "member",
    "readonly": "readonly",
    "ro": "readonly",
    "只读成员": "readonly",
    "只读": "readonly",
}

SESSION_SCOPE_COMMAND_ALIASES: dict[str, Literal["chat", "thread", "hybrid"]] = {
    "hybrid": "hybrid",
    "混合": "hybrid",
    "主对话+子话题": "hybrid",
    "chat": "chat",
    "仅主对话": "chat",
    "主对话": "chat",
    "全群共享": "chat",
    "thread": "thread",
    "全话题隔离": "thread",
    "按话题隔离": "thread",
    "话题": "thread",
}

_SESSION_SCOPE_TOGGLE_CYCLE: dict[str, Literal["chat", "thread", "hybrid"]] = {
    "hybrid": "chat",
    "chat": "thread",
    "thread": "hybrid",
}

CAPABILITY_SHORT_LABELS: dict[str, str] = {
    "can_chat": "chat",
    "can_use_local_files": "files",
    "can_run_commands": "cmd",
    "can_access_feishu_docs": "docs",
    "can_write_feishu_docs": "docs_write",
    "can_use_local_conversations": "local_conv",
    "can_manage_goals": "goals",
    "can_use_swarm": "swarm",
    "can_admin_commands": "admin_cmd",
}

_ADMIN_ONLY_COMMANDS: frozenset[str] = frozenset(
    {
        "/ws",
        "/doc",
        "/model",
        "/account",
        "/autoapprove",
        "/new",
        "/compact",
        "/role",
        "/group",
        "/usage",
        "/topic",
        "/fork",
        "/rename",
        "/approvals",
        "/confirm",
    }
)

COMMAND_ALIASES: dict[str, str] = {
    "/": "/menu",
    "/?": "/menu",
    "/m": "/menu",
    "/h": "/help",
    "/s": "/status",
    "/c": "/context",
    "/u": "/usage",
    "/a": "/account",
    "/user": "/account",
    "/profile": "/account",
    "/mod": "/model",
    "/q": "/queue",
    "/goals": "/goal",
    "/alarm": "/remind",
    "/alarms": "/remind",
    "/convs": "/conv",
    "/steer": "/now",
    "/swarms": "/swarm",
    "/rn": "/rename",
    "/cwd": "/ws",
    "/reset": "/new",
    "/members": "/role",
}

KNOWN_COMMANDS: frozenset[str] = frozenset(
    {
        "/",
        "/?",
        "/menu",
        "/m",
        "/help",
        "/h",
        "/status",
        "/s",
        "/context",
        "/c",
        "/usage",
        "/u",
        "/compact",
        "/swarm",
        "/swarms",
        "/goal",
        "/goals",
        "/remind",
        "/alarm",
        "/alarms",
        "/new",
        "/reset",
        "/topic",
        "/fork",
        "/rename",
        "/rn",
        "/ws",
        "/cwd",
        "/doc",
        "/account",
        "/a",
        "/user",
        "/profile",
        "/model",
        "/mod",
        "/conv",
        "/convs",
        "/resume",
        "/autoapprove",
        "/approvals",
        "/confirm",
        "/cancel",
        "/now",
        "/steer",
        "/queue",
        "/q",
        "/role",
        "/members",
        "/group",
    }
)

ResolveApprovalFn = Callable[
    [str, str, Literal["approve", "cancel"]],
    Awaitable[PendingApproval],
]
ResolveAllApprovalsFn = Callable[
    [str, str, Literal["approve", "cancel"]],
    Awaitable[list[PendingApproval]],
]
CancelTurnFn = Callable[[str], bool]
ListQueueFn = Callable[[str], list[str]]
ClearQueueFn = Callable[[str], Awaitable[int]]


@dataclass(slots=True)
class CommandResponse:
    """Output of a slash command execution (either an interactive card or plain text)."""

    card: dict[str, Any] | None = None
    text: str | None = None
    send_to_conversation_id: str | None = None
    send_to_conversation_title: str | None = None
    send_prompt: str | None = None
    compact_conversation_id: str | None = None
    compact_instructions: str = ""
    trigger_goal_id: str | None = None
    swarm_prompt: str | None = None
    swarm_graph_id: str | None = None
    swarm_board_id: str | None = None
    topic_create: bool = False
    topic_create_title: str | None = None
    topic_create_prompt: str | None = None
    topic_create_mode: Literal["auto", "fork", "new"] = "auto"
    topic_rename_title: str | None = None
    # Goal IDs whose persistent in-place Goal card should be refreshed after this command
    updated_goal_ids: list[str] = field(default_factory=list)


class SlashCommandHandler:
    """Parses and handles chat-level slash commands."""

    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        conversations_service: LocalConversationsService | None = None,
        runtime_info: AgyRuntimeInfoService | None = None,
        swarm_inspector: SwarmInspectorService | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.client = client
        self.conversations_service = (
            conversations_service
            if conversations_service is not None
            else LocalConversationsService(settings)
        )
        self.runtime_info = (
            runtime_info
            if runtime_info is not None
            else AgyRuntimeInfoService(settings)
        )
        self.swarm_inspector = (
            swarm_inspector
            if swarm_inspector is not None
            else SwarmInspectorService(settings)
        )

    @staticmethod
    def is_swarm_hex_prefix(token: str) -> bool:
        t = (token or "").strip()
        return 4 <= len(t) <= 64 and all(c in "0123456789abcdefABCDEF-" for c in t)

    @classmethod
    def is_swarm_inspect_subcommand(cls, raw_cmd: str, args: list[str]) -> bool:
        """Return True when `/swarm ...` is a read-only inspection subcommand (safe OOB)."""
        if raw_cmd.strip().lower() == "/swarms":
            return True
        if not args:
            return True
        sub = args[0].strip().lower()
        if sub in ("list", "ls"):
            return len(args) <= 2
        if sub in ("board", "b", "status", "graph", "img", "png"):
            return len(args) == 1 or (len(args) == 2 and cls.is_swarm_hex_prefix(args[1]))
        if sub in ("posts", "feed", "log"):
            if len(args) == 1:
                return True
            if len(args) == 2:
                return args[1].isdigit() or cls.is_swarm_hex_prefix(args[1])
            if len(args) == 3:
                return cls.is_swarm_hex_prefix(args[1]) and args[2].isdigit()
            return False
        return sub == "help" and len(args) == 1

    @staticmethod
    def canonical_command(cmd: str) -> str:
        low = (cmd or "").strip().lower()
        return COMMAND_ALIASES.get(low, low)

    @staticmethod
    def parse_command(text: str) -> tuple[str, list[str]] | None:
        """Return `(command, args)` if `text` starts with a known slash command, else `None`."""
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped.split()
        cmd = parts[0].lower()
        if cmd not in KNOWN_COMMANDS:
            return None
        # Only bare `/` (no trailing arguments) opens the command palette, so `/ some text` stays normal text
        if cmd == "/" and len(parts) > 1:
            return None
        return cmd, parts[1:]

    @classmethod
    def is_command(cls, text: str) -> bool:
        return cls.parse_command(text) is not None

    def build_menu_card_sync(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        session: ChatSession,
        active_running: bool = False,
        feishu_chat_id: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        queue_count: int = 0,
        is_group: bool = False,
        can_admin: bool = True,
    ) -> dict[str, Any]:
        """Build the interactive `/` command palette card bound to this session/topic."""
        global_acct_override = self._global_account_override()
        effective_acct = self.runtime_info.resolve_effective_account(
            session,
            global_default_override=global_acct_override,
        )
        effective_model = self.runtime_info.resolve_effective_model(
            session,
            account_name=effective_acct.name,
        )
        pending_count = len(self.store.list_pending_approvals(chat_id))
        active_goals_count = len(
            self.store.list_goal_tasks(statuses=("active", "paused"), limit=50)
        )
        return build_command_menu_card(
            session,
            effective_account=effective_acct,
            effective_model=effective_model,
            active_running=active_running,
            queue_count=queue_count,
            pending_approvals_count=pending_count,
            active_goals_count=active_goals_count,
            feishu_chat_id=feishu_chat_id or chat_id.split("::thread::", 1)[0],
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            requester_open_id=sender_open_id,
            is_group=is_group,
            can_admin=can_admin,
        )

    def _deny_command(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        cmd: str,
        permissions: EffectivePermissions,
        reason: str,
    ) -> CommandResponse:
        self.store.append_audit_log(
            actor_open_id=sender_open_id or "unknown",
            chat_id=chat_id,
            action=f"slash_{cmd.lstrip('/')}",
            target=chat_id,
            status="denied",
            detail={"role": permissions.role, "reason": reason},
        )
        return CommandResponse(card=build_error_card("权限不足", reason))

    async def execute(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        text: str,
        session: ChatSession,
        active_running: bool = False,
        feishu_chat_id: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        resolve_approval: ResolveApprovalFn | None = None,
        resolve_all_approvals: ResolveAllApprovalsFn | None = None,
        cancel_turn: CancelTurnFn | None = None,
        list_queue: ListQueueFn | None = None,
        clear_queue: ClearQueueFn | None = None,
        permissions: EffectivePermissions | None = None,
        mentions: list[dict[str, Any]] | None = None,
        chat_type: str = "",
        bot_open_id: str = "",
        bot_name: str = "",
        running_turn_owner: str | None = None,
    ) -> CommandResponse | None:
        """Execute a recognized slash command and return its card/text response."""
        parsed = self.parse_command(text)
        if parsed is None:
            return None
        raw_cmd, args = parsed
        cmd = self.canonical_command(raw_cmd)
        resolved_feishu_chat = feishu_chat_id or chat_id.split("::thread::", 1)[0]
        is_group_chat = chat_type == "group" or "::thread::" in chat_id or reply_in_thread

        # Per-member RBAC enforcement across slash commands
        if permissions is not None:
            role_label = format_role_name(permissions.role)
            if cmd in _ADMIN_ONLY_COMMANDS and not permissions.can_admin_commands:
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"命令 `{raw_cmd}` 仅限管理员执行（当前角色：{role_label}）。",
                )
            if cmd in ("/conv", "/resume") and not permissions.can_use_local_conversations:
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"命令 `{raw_cmd}` 需要 `local_conv` 跨会话权限（当前角色：{role_label}）。",
                )
            if cmd == "/context" and args and not permissions.can_use_local_conversations:
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"查看其他本机对话上下文需要 `local_conv` 权限（当前角色：{role_label}）。",
                )
            if cmd in ("/goal", "/remind") and not permissions.can_manage_goals:
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"命令 `{raw_cmd}` 需要 `goals` 目标监督权限（当前角色：{role_label}）。",
                )
            if cmd == "/swarm" and not permissions.can_use_swarm:
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"命令 `{raw_cmd}` 需要 `swarm` 协作权限（当前角色：{role_label}）。",
                )
            if cmd == "/cancel":
                if args and not permissions.can_admin_commands:
                    return self._deny_command(
                        chat_id=chat_id,
                        sender_open_id=sender_open_id,
                        cmd=cmd,
                        permissions=permissions,
                        reason=f"取消高风险审批单仅限管理员操作（当前角色：{role_label}）。",
                    )
                if (
                    not args
                    and running_turn_owner
                    and running_turn_owner != sender_open_id
                    and not permissions.can_admin_commands
                ):
                    return self._deny_command(
                        chat_id=chat_id,
                        sender_open_id=sender_open_id,
                        cmd=cmd,
                        permissions=permissions,
                        reason="仅管理员或当前任务发起人可以中断正在运行的任务。",
                    )
            if (
                cmd == "/queue"
                and args
                and args[0].strip().lower() in ("clear", "cancel", "clean", "empty", "drop")
                and not permissions.can_admin_commands
            ):
                return self._deny_command(
                    chat_id=chat_id,
                    sender_open_id=sender_open_id,
                    cmd=cmd,
                    permissions=permissions,
                    reason=f"清空会话待执行队列仅限管理员执行（当前角色：{role_label}）。",
                )

        if cmd == "/menu":
            queue_count = len(list_queue(chat_id)) if list_queue is not None else 0
            menu_card = await asyncio.to_thread(
                self.build_menu_card_sync,
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                session=session,
                active_running=active_running,
                feishu_chat_id=resolved_feishu_chat,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
                queue_count=queue_count,
                is_group=is_group_chat,
                can_admin=(permissions is None or permissions.can_admin_commands),
            )
            return CommandResponse(card=menu_card)

        if cmd == "/group":
            return self._handle_group_command(
                session_key=chat_id,
                feishu_chat_id=resolved_feishu_chat,
                sender_open_id=sender_open_id,
                args=args,
                is_group=is_group_chat,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
            )

        if cmd == "/role":
            return self._handle_role_command(
                session_key=chat_id,
                feishu_chat_id=resolved_feishu_chat,
                sender_open_id=sender_open_id,
                args=args,
                is_group=is_group_chat,
                mentions=mentions or [],
                bot_open_id=bot_open_id,
                bot_name=bot_name,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
            )

        if cmd == "/help":
            return CommandResponse(card=build_help_card())

        if cmd == "/status":
            pending = self.store.list_pending_approvals(chat_id)
            session_goals = self.store.list_goal_tasks(
                session_key=chat_id,
                statuses=("active", "paused"),
                limit=1,
            )
            global_acct_override = self._global_account_override()
            snapshot = await asyncio.to_thread(
                self.runtime_info.inspect_context,
                session,
                pending_count=len(pending),
                active_running=active_running,
                global_account_override=global_acct_override,
            )
            return CommandResponse(
                card=build_status_card(
                    session,
                    settings=self.settings,
                    pending_count=len(pending),
                    active_running=active_running,
                    context_snapshot=snapshot,
                    effective_model=snapshot.effective_model,
                    effective_account=snapshot.effective_account,
                    active_goal=session_goals[0] if session_goals else None,
                )
            )

        if cmd == "/context":
            return await self._handle_context(
                chat_id=chat_id,
                session=session,
                args=args,
                active_running=active_running,
            )

        if cmd == "/usage":
            return await self._handle_usage(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                session=session,
                args=args,
            )

        if cmd in ("/account", "/user", "/profile"):
            return await self._handle_account(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                session=session,
                args=args,
            )

        if cmd == "/compact":
            return self._handle_compact(session=session, args=args)

        if cmd == "/swarm":
            return self._handle_swarm(
                raw_cmd=raw_cmd,
                session=session,
                text=text,
                args=args,
                feishu_chat_id=feishu_chat_id or chat_id.split("::thread::", 1)[0],
                reply_to_message_id=reply_to_message_id or "",
                reply_in_thread=reply_in_thread,
            )

        if cmd in ("/goal", "/goals"):
            return self._handle_goal(
                session_key=chat_id,
                feishu_chat_id=feishu_chat_id or chat_id.split("::thread::", 1)[0],
                sender_open_id=sender_open_id,
                text=text,
                args=args,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
                cancel_turn=cancel_turn,
            )

        if cmd in ("/remind", "/alarm", "/alarms"):
            return self._handle_remind(
                session_key=chat_id,
                feishu_chat_id=feishu_chat_id or chat_id.split("::thread::", 1)[0],
                sender_open_id=sender_open_id,
                text=text,
                args=args,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
                cancel_turn=cancel_turn,
            )

        if cmd == "/new":
            self.store.clear_session_conversation(chat_id)
            eff_acct = self._effective_account(session)
            return CommandResponse(
                card=build_info_card(
                    "🆕 已开启新对话",
                    (
                        "已清空当前会话的 Antigravity 上下文。\n\n"
                        f"- 当前账号：{eff_acct.markdown_label}（{eff_acct.source}）\n"
                        f"- 当前工作区：`{session.workspace_name}`\n"
                        f"- 默认文档：`{session.doc_alias or '(未设置)'}`"
                    ),
                    template="green",
                )
            )

        if cmd == "/topic":
            return self._handle_topic(raw_cmd=raw_cmd, text=text)

        if cmd == "/fork":
            return self._handle_fork(raw_cmd=raw_cmd, text=text)

        if cmd == "/rename":
            return self._handle_rename(raw_cmd=raw_cmd, text=text)

        if cmd == "/ws":
            return self._handle_workspace(session, args)

        if cmd == "/doc":
            return self._handle_doc(session, args)

        if cmd == "/model":
            return await self._handle_model(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                session=session,
                args=args,
            )

        if cmd in ("/conv", "/convs"):
            return self._handle_conv(chat_id=chat_id, session=session, text=text, args=args)

        if cmd == "/resume":
            return self._handle_conv_attach(session=session, args=args)

        if cmd == "/autoapprove":
            return self._handle_autoapprove(session=session, args=args)

        if cmd == "/approvals":
            return self._handle_approvals(chat_id)

        if cmd == "/confirm":
            return await self._handle_confirm(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                args=args,
                resolve_approval=resolve_approval,
                resolve_all_approvals=resolve_all_approvals,
            )

        if cmd == "/cancel":
            return await self._handle_cancel(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                args=args,
                resolve_approval=resolve_approval,
                resolve_all_approvals=resolve_all_approvals,
                cancel_turn=cancel_turn,
            )

        if cmd in ("/queue", "/q"):
            return await self._handle_queue(
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                args=args,
                active_running=active_running,
                list_queue=list_queue,
                clear_queue=clear_queue,
            )

        if cmd in ("/now", "/steer"):
            return CommandResponse(
                card=build_info_card(
                    "⚡ 立刻插话 (/now)",
                    "使用 `/now <新指令>` 可直接打断当前回合、保留上下文并立刻插话执行；运行中发消息后也可直接点击排队卡片上的「⚡ 立刻插话」或发送 `/now`。",
                )
            )

        return None

    @staticmethod
    def _extract_command_rest(raw_cmd: str, text: str) -> str:
        stripped = (text or "").strip()
        if stripped.lower().startswith(raw_cmd.lower()):
            return stripped[len(raw_cmd) :].strip()
        parts = stripped.split(None, 1)
        return parts[1].strip() if len(parts) > 1 else ""

    @staticmethod
    def _split_topic_title_and_prompt(rest: str) -> tuple[str, str | None]:
        """Split `<title>` and optional `<initial_prompt>` separated by newline or `::`."""
        initial_prompt: str | None = None
        if "\n" in rest:
            lines = rest.splitlines()
            raw_title = ""
            remaining_lines: list[str] = []
            for line in lines:
                if not raw_title and line.strip():
                    raw_title = line.strip()
                elif raw_title:
                    remaining_lines.append(line)
            title = " ".join(raw_title.split()).strip()
            joined_rest = "\n".join(remaining_lines).strip()
            if joined_rest:
                initial_prompt = joined_rest
        elif "::" in rest:
            left, right = rest.split("::", 1)
            title = " ".join(left.split()).strip()
            right_clean = right.strip()
            if right_clean:
                initial_prompt = right_clean
        else:
            title = " ".join(rest.split()).strip()

        if len(title) > 80:
            title = title[:79].rstrip() + "…"
        return title, initial_prompt

    def _handle_topic(self, *, raw_cmd: str, text: str) -> CommandResponse:
        rest = self._extract_command_rest(raw_cmd, text)
        if not rest or rest.strip().lower() in ("-h", "--help", "help"):
            return CommandResponse(
                card=build_info_card(
                    "📌 创建话题 (/topic)",
                    (
                        "由机器人在话题群发出带清晰标题的根卡片来创建新 `#` 话题，后续 14 天内可随时 `/rename <新标题>` 原地改名。\n\n"
                        "**默认语义（按发送位置自动适配）：**\n"
                        "- **在「Gemini助手」私聊发送 `/topic <标题>`** → 创建**纯新空白对话** `#` 话题\n"
                        "- **在已有群话题内发送 `/topic <标题>`** → **自动原生 Fork** 当前对话上下文到新 `#` 话题（与原话题互不干扰）\n\n"
                        "**显式选项 & 附带首条任务：**\n"
                        "- `/topic --new <标题>`（或 `-n`）— 在已有话题内强制创建**纯新空白对话**\n"
                        "- `/topic --fork [标题]`（或 `/fork [标题]`）— 显式 Fork 当前对话（可省略标题自动命名）\n"
                        "- 标题后**换行**或用 **`::`** 写任务内容 — 创建后立刻在新话题开始执行\n\n"
                        "**示例：**\n"
                        "`/topic Unitree 12.1 调试`\n"
                        "`/topic --new 独立新任务`"
                    ),
                    template="blue",
                )
            )

        mode: Literal["auto", "fork", "new"] = "auto"
        first_line, sep, tail_lines = rest.partition("\n")
        first_parts = first_line.strip().split(None, 1)
        first_tok = first_parts[0].lower() if first_parts else ""
        if first_tok in ("--new", "-n", "--fresh"):
            mode = "new"
            after_flag_first = first_parts[1].strip() if len(first_parts) > 1 else ""
            rest = f"{after_flag_first}{sep}{tail_lines}".strip() if sep else after_flag_first
        elif first_tok in ("--fork", "-f"):
            mode = "fork"
            after_flag_first = first_parts[1].strip() if len(first_parts) > 1 else ""
            rest = f"{after_flag_first}{sep}{tail_lines}".strip() if sep else after_flag_first

        if mode == "fork" and not rest:
            return CommandResponse(
                topic_create=True,
                topic_create_title=None,
                topic_create_prompt=None,
                topic_create_mode="fork",
            )

        if mode == "fork" and rest.startswith("::"):
            prompt_only = rest[2:].strip() or None
            return CommandResponse(
                topic_create=True,
                topic_create_title=None,
                topic_create_prompt=prompt_only,
                topic_create_mode="fork",
            )

        title, initial_prompt = self._split_topic_title_and_prompt(rest)
        if not title:
            return CommandResponse(
                card=build_error_card(
                    "话题标题不能为空",
                    "请提供有效标题，例如：`/topic Unitree 12.1 调试` 或 `/topic --new 独立任务`",
                )
            )
        return CommandResponse(
            topic_create=True,
            topic_create_title=title,
            topic_create_prompt=initial_prompt,
            topic_create_mode=mode,
        )

    def _handle_fork(self, *, raw_cmd: str, text: str) -> CommandResponse:
        rest = self._extract_command_rest(raw_cmd, text)
        if rest.strip().lower() in ("-h", "--help", "help"):
            return CommandResponse(
                card=build_info_card(
                    "🌿 分支当前对话 (/fork)",
                    (
                        "原生克隆当前会话的完整 AI 上下文到一个全新独立的 `#` 话题，原话题与分支话题互不干扰，后续 14 天内可随时 `/rename` 原地改名。\n\n"
                        "**用法（支持在群话题或「Gemini助手」私聊内发送）：**\n"
                        "- `/fork` — 不带标题，自动以 `<原话题名> · Fork` 命名并创建分支\n"
                        "- `/fork <新标题>` — 以指定标题创建分支话题\n"
                        "- `/fork <新标题>` 换行或用 `::` 写任务内容 — 创建分支并立刻执行\n"
                        "- `/fork :: <任务内容>` — 自动命名创建分支并立刻执行\n\n"
                        "> 原话题的后台 `/goal` 与定时提醒会留在原话题，不会被搬走。"
                    ),
                    template="blue",
                )
            )

        if not rest:
            return CommandResponse(
                topic_create=True,
                topic_create_title=None,
                topic_create_prompt=None,
                topic_create_mode="fork",
            )

        if rest.startswith("::"):
            prompt_only = rest[2:].strip() or None
            return CommandResponse(
                topic_create=True,
                topic_create_title=None,
                topic_create_prompt=prompt_only,
                topic_create_mode="fork",
            )

        title, initial_prompt = self._split_topic_title_and_prompt(rest)
        return CommandResponse(
            topic_create=True,
            topic_create_title=title or None,
            topic_create_prompt=initial_prompt,
            topic_create_mode="fork",
        )

    def _handle_rename(self, *, raw_cmd: str, text: str) -> CommandResponse:
        rest = self._extract_command_rest(raw_cmd, text)
        new_title = " ".join(rest.split()).strip()
        if not new_title:
            return CommandResponse(
                card=build_info_card(
                    "✏️ 重命名话题 (/rename)",
                    (
                        "**用法**：`/rename <新标题>`（短别名 `/rn <新标题>`）\n\n"
                        "- **机器人创建的话题（`/topic` 或已迁名）**：直接原地更新根卡片标题与飞书左侧 `#` 列表名称（14 天内随时可改）。\n"
                        "- **你手动发首条消息创建的旧话题**：由于飞书接口不允许机器人编辑用户消息，会自动以 `<新标题>` 创建新话题，并将当前对话上下文（`conversation_id`）、账号、模型、工作区与后台目标无缝迁过去。"
                    ),
                    template="blue",
                )
            )
        if len(new_title) > 80:
            new_title = new_title[:79].rstrip() + "…"
        return CommandResponse(topic_rename_title=new_title)

    async def _handle_queue(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        args: list[str],
        active_running: bool,
        list_queue: ListQueueFn | None,
        clear_queue: ClearQueueFn | None,
    ) -> CommandResponse:
        sub = args[0].strip().lower() if args else "list"
        if sub in ("clear", "cancel", "clean", "empty", "drop"):
            cleared = await clear_queue(chat_id) if clear_queue is not None else 0
            if cleared > 0:
                return CommandResponse(
                    card=build_info_card(
                        "🗑 已清空待执行队列",
                        f"已取消当前会话中尚未执行的 **{cleared} 条**排队消息。",
                        template="grey",
                    )
                )
            return CommandResponse(
                card=build_info_card(
                    "📥 待执行队列为空",
                    "当前会话没有可清空的排队消息。",
                    template="blue",
                )
            )

        if sub not in ("list", "ls", "show", "status"):
            return CommandResponse(
                card=build_error_card(
                    "队列命令用法",
                    "可用命令：\n- `/queue`（或 `/q`）— 查看当前待执行队列\n- `/queue clear` — 清空尚未执行的排队消息\n- `/now <新指令>`（或 `/steer <新指令>`）— 立刻打断并插话执行",
                )
            )

        messages = list_queue(chat_id) if list_queue is not None else []
        return CommandResponse(
            card=build_queue_list_card(
                messages,
                session_key=chat_id,
                requester_open_id=sender_open_id,
                merge_enabled=self.settings.feishu.queue_merge_messages,
                active_running=active_running,
            )
        )

    def _resolve_target_swarm(
        self,
        session: ChatSession,
        target_id: str | None = None,
        *,
        max_posts: int = 20,
    ) -> SwarmSnapshot | None:
        if target_id:
            return self.swarm_inspector.inspect_swarm(target_id, max_posts=max_posts)
        if session.agy_conversation_id:
            own = self.swarm_inspector.inspect_swarm(
                session.agy_conversation_id,
                max_posts=max_posts,
            )
            if own is not None:
                return own
        recent = self.swarm_inspector.list_swarms(limit=1)
        if recent:
            return self.swarm_inspector.inspect_swarm(recent[0].swarm_id, max_posts=max_posts)
        return None

    def _handle_swarm(
        self,
        *,
        raw_cmd: str,
        session: ChatSession,
        text: str,
        args: list[str],
        feishu_chat_id: str,
        reply_to_message_id: str,
        reply_in_thread: bool,
    ) -> CommandResponse:
        # 1. `/swarms [query]` or `/swarm list [query]`
        if raw_cmd.strip().lower() == "/swarms":
            query = " ".join(args).strip()
            swarms = self.swarm_inspector.list_swarms(limit=15, query=query)
            return CommandResponse(
                card=build_swarm_list_card(
                    swarms,
                    current_conversation_id=session.agy_conversation_id,
                    query=query,
                )
            )

        if not args:
            # Bare `/swarm`: open current session's board if active, else show local list
            if session.agy_conversation_id:
                own = self.swarm_inspector.inspect_swarm(session.agy_conversation_id)
                if own is not None:
                    return CommandResponse(
                        card=build_swarm_board_card(
                            own,
                            chat_id=feishu_chat_id,
                            reply_to_message_id=reply_to_message_id,
                            reply_in_thread=reply_in_thread,
                            auto_refreshing=(own.status != "completed"),
                        ),
                        swarm_board_id=own.swarm_id,
                    )
            swarms = self.swarm_inspector.list_swarms(limit=12)
            return CommandResponse(
                card=build_swarm_list_card(
                    swarms,
                    current_conversation_id=session.agy_conversation_id,
                )
            )

        # 2. Read-only inspection subcommands (OOB-safe)
        if self.is_swarm_inspect_subcommand(raw_cmd, args):
            sub = args[0].strip().lower()
            if sub == "help":
                return CommandResponse(
                    card=build_info_card(
                        "🐝 Swarm 分布式协作使用指南",
                        (
                            "**发起多 Agent 并行协作：**\n"
                            "- 直接对话说「用 swarm 帮我做…」即可通过 `start_feishu_swarm` 自动拉起原生 Swarm 与实时看板，无需手打命令；\n"
                            "- 也可发 `/swarm <任务描述>` 直接启动原生 Antigravity Swarm，执行中流式卡片实时展示成员花名册与留言板，完成后自动发送高清分布式协作关系图。\n\n"
                            "**查看分布式效果（支持当前会话与本机所有 tmux 终端）：**\n"
                            "- `/swarm list [关键词]`（或 `/swarms`）— 列出最近本机 Swarm\n"
                            "- `/swarm board [ID前缀]` — 查看分布式看板（目标、并行线程、成员状态、留言板；进行中自动刷新 + 一键画图）\n"
                            "- `/swarm graph [ID前缀]` — 生成并发送高清分布式协作关系图 PNG\n"
                            "- `/swarm posts [ID前缀] [条数]` — 查看留言板详细发帖记录"
                        ),
                        template="indigo",
                    )
                )

            if sub in ("list", "ls"):
                query = args[1].strip() if len(args) >= 2 else ""
                swarms = self.swarm_inspector.list_swarms(limit=15, query=query)
                return CommandResponse(
                    card=build_swarm_list_card(
                        swarms,
                        current_conversation_id=session.agy_conversation_id,
                        query=query,
                    )
                )

            if sub in ("board", "b", "status"):
                target = args[1].strip() if len(args) >= 2 else None
                try:
                    snap = self._resolve_target_swarm(session, target, max_posts=20)
                except FeishuAgentError as exc:
                    return CommandResponse(card=build_error_card("查找 Swarm 失败", str(exc)))
                if snap is None:
                    detail = (
                        f"未找到匹配 `{target}` 的 Swarm 记录，请发送 `/swarm list` 查看可用 ID。"
                        if target
                        else "当前会话及本机尚未发现任何 Swarm 记录。发送 `/swarm <任务描述>` 即可启动。"
                    )
                    return CommandResponse(card=build_info_card("🐝 未找到 Swarm", detail))
                return CommandResponse(
                    card=build_swarm_board_card(
                        snap,
                        chat_id=feishu_chat_id,
                        reply_to_message_id=reply_to_message_id,
                        reply_in_thread=reply_in_thread,
                        auto_refreshing=(snap.status != "completed"),
                    ),
                    swarm_board_id=snap.swarm_id,
                )

            if sub in ("graph", "img", "png"):
                target = args[1].strip() if len(args) >= 2 else None
                try:
                    snap = self._resolve_target_swarm(session, target, max_posts=20)
                except FeishuAgentError as exc:
                    return CommandResponse(card=build_error_card("查找 Swarm 失败", str(exc)))
                if snap is None:
                    detail = (
                        f"未找到匹配 `{target}` 的 Swarm 记录，请发送 `/swarm list` 查看可用 ID。"
                        if target
                        else "当前会话及本机尚未发现任何 Swarm 记录。"
                    )
                    return CommandResponse(card=build_info_card("🐝 未找到 Swarm", detail))
                return CommandResponse(swarm_graph_id=snap.swarm_id)

            if sub in ("posts", "feed", "log"):
                target: str | None = None
                limit = 12
                if len(args) == 2:
                    if args[1].isdigit():
                        limit = max(1, min(20, int(args[1])))
                    else:
                        target = args[1].strip()
                elif len(args) >= 3:
                    target = args[1].strip()
                    if args[2].isdigit():
                        limit = max(1, min(20, int(args[2])))
                try:
                    snap = self._resolve_target_swarm(session, target, max_posts=max(20, limit))
                except FeishuAgentError as exc:
                    return CommandResponse(card=build_error_card("查找 Swarm 失败", str(exc)))
                if snap is None:
                    detail = (
                        f"未找到匹配 `{target}` 的 Swarm 记录，请发送 `/swarm list` 查看可用 ID。"
                        if target
                        else "当前会话及本机尚未发现任何 Swarm 记录。"
                    )
                    return CommandResponse(card=build_info_card("🐝 未找到 Swarm", detail))
                return CommandResponse(
                    card=build_swarm_posts_card(
                        snap,
                        limit=limit,
                        chat_id=feishu_chat_id,
                        reply_to_message_id=reply_to_message_id,
                        reply_in_thread=reply_in_thread,
                    )
                )

        # 3. Native `/swarm <task>`: preserve exact multiline text after `/swarm`
        parts = text.strip().split(None, 1)
        task_body = parts[1].strip() if len(parts) > 1 else ""
        if not task_body:
            return CommandResponse(
                card=build_error_card(
                    "缺少 Swarm 任务描述",
                    "请提供任务描述，例如：`/swarm 给三个模块并行补齐单测并交叉验证`。",
                )
            )
        return CommandResponse(swarm_prompt=f"/swarm {task_body}")

    def _handle_workspace(self, session: ChatSession, args: list[str]) -> CommandResponse:
        items = self.settings.workspaces.items
        if not args:
            if not items:
                return CommandResponse(
                    card=build_info_card("📁 工作区列表", "当前尚未配置任何工作区。")
                )
            lines: list[str] = ["**已配置的工作区白名单：**\n"]
            for name, entry in items.items():
                marker = " ✅ *(当前)*" if name == session.workspace_name else ""
                desc = f" — {entry.description}" if entry.description else ""
                lines.append(f"- `{name}`{marker}: `{entry.path}`{desc}")
            lines.append("\n使用 `/ws <名称>` 切换工作区（切换时会自动重置当前对话上下文）。")
            return CommandResponse(card=build_info_card("📁 工作区列表", "\n".join(lines)))

        target = args[0].strip()
        if target not in items:
            available = ", ".join(f"`{k}`" for k in sorted(items)) or "(无)"
            return CommandResponse(
                card=build_error_card(
                    "工作区不在白名单中",
                    f"未找到工作区 `{target}`。\n\n可用工作区：{available}",
                )
            )

        updated = session.model_copy(
            update={
                "workspace_name": target,
                "agy_conversation_id": None,
            }
        )
        self.store.upsert_session(updated)
        resolved_path = self.settings.resolve_workspace_path(target)
        return CommandResponse(
            card=build_info_card(
                "📁 已切换工作区",
                (
                    f"当前工作区已切换为 **`{target}`** (`{resolved_path}`)。\n\n"
                    "为保证沙箱上下文隔离，已自动重置本会话的对话 ID。"
                ),
                template="green",
            )
        )

    def _handle_doc(self, session: ChatSession, args: list[str]) -> CommandResponse:
        items = self.settings.docs.items
        if not args:
            if not items:
                return CommandResponse(
                    card=build_info_card(
                        "📄 飞书文档列表",
                        "当前未在 `config.yaml` 中配置固定文档别名，你可以直接在对话中粘贴飞书文档/知识库链接。",
                    )
                )
            lines: list[str] = ["**已配置的飞书文档别名：**\n"]
            for alias, entry in items.items():
                marker = " ✅ *(当前默认)*" if alias == session.doc_alias else ""
                desc = f" — {entry.description}" if entry.description else ""
                lines.append(f"- `{alias}`{marker}{desc}\n  `{entry.target}`")
            lines.append("\n使用 `/doc <别名>` 切换当前默认文档，或在消息中直接粘贴飞书文档链接。")
            return CommandResponse(card=build_info_card("📄 飞书文档列表", "\n".join(lines)))

        target = args[0].strip()
        if target not in items:
            available = ", ".join(f"`{k}`" for k in sorted(items)) or "(无)"
            return CommandResponse(
                card=build_error_card(
                    "未找到文档别名",
                    (
                        f"配置中不存在文档别名 `{target}`。\n\n"
                        f"已配置别名：{available}\n"
                        "提示：也可以直接在消息中粘贴任意已授权的飞书文档或知识库 URL。"
                    ),
                )
            )

        updated = session.model_copy(update={"doc_alias": target})
        self.store.upsert_session(updated)
        entry = items[target]
        return CommandResponse(
            card=build_info_card(
                "📄 已切换默认文档",
                f"当前默认文档已切换为 **`{target}`**。\n- 目标：`{entry.target}`",
                template="green",
            )
        )

    def _global_account_override(self) -> str | None:
        return self.store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY)

    def _effective_account(self, session: ChatSession) -> EffectiveAccountInfo:
        return self.runtime_info.resolve_effective_account(
            session,
            global_default_override=self._global_account_override(),
        )

    async def _handle_usage(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        session: ChatSession,
        args: list[str],
    ) -> CommandResponse:
        effective_acct = await asyncio.to_thread(self._effective_account, session)
        if args:
            target = " ".join(args).strip()
            if target.lower() in ("all", "a", "list", "compare"):
                try:
                    entries = await asyncio.to_thread(self.runtime_info.get_all_usage)
                except FeishuAgentError as exc:
                    return CommandResponse(card=build_error_card("获取全部账号配额失败", str(exc)))
                return CommandResponse(
                    card=build_all_usage_card(
                        entries,
                        effective_account=effective_acct,
                        session_key=chat_id,
                        requester_open_id=sender_open_id,
                    )
                )
            try:
                chosen = await asyncio.to_thread(self.runtime_info.resolve_account_choice, target)
                report = await asyncio.to_thread(self.runtime_info.get_usage_for_account, chosen)
            except FeishuAgentError as exc:
                return CommandResponse(card=build_error_card("获取配额用量失败", str(exc)))
            return CommandResponse(card=build_usage_card(report))

        try:
            report = await asyncio.to_thread(self.runtime_info.get_usage_for_account, effective_acct)
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("获取配额用量失败", str(exc)))
        return CommandResponse(card=build_usage_card(report))

    async def _handle_account(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        session: ChatSession,
        args: list[str],
    ) -> CommandResponse:
        global_override = self._global_account_override()
        if not args or args[0].strip().lower() in ("list", "ls", "show", "status"):
            accounts = await asyncio.to_thread(self.runtime_info.list_accounts)
            effective_acct = await asyncio.to_thread(
                self.runtime_info.resolve_effective_account,
                session,
                global_default_override=global_override,
            )
            return CommandResponse(
                card=build_accounts_card(
                    effective_account=effective_acct,
                    accounts=accounts,
                    config_default_binary=self.settings.agy.binary,
                    global_default_override=global_override,
                    session_key=chat_id,
                    requester_open_id=sender_open_id,
                )
            )

        sub = args[0].strip().lower()
        rest = args[1:]

        # Reset current session override (`/account reset` / `/account clear` / `/account default`)
        if sub in ("reset", "clear", "inherit") or (sub == "default" and not rest):
            updated = session.model_copy(update={"account_override": None})
            self.store.upsert_session(updated)
            fallback_acct = await asyncio.to_thread(
                self.runtime_info.resolve_effective_account,
                updated,
                global_default_override=global_override,
            )
            self.store.append_audit_log(
                actor_open_id=sender_open_id,
                chat_id=chat_id,
                action="slash_account_switch",
                target=fallback_acct.name,
                status="ok",
                detail={"scope": "session_reset", "effective_account": fallback_acct.name},
            )
            return CommandResponse(
                card=build_info_card(
                    "👤 已恢复默认账号",
                    (
                        f"已清除当前会话的账号覆盖，现使用：{fallback_acct.markdown_label}"
                        f"（{fallback_acct.source}）。\n\n"
                        "上下文对话 ID 已保留，无需重启。"
                    ),
                    template="green",
                )
            )

        # Runtime global default switch (`/account default <acct|reset>` or `/account global <acct|reset>`)
        if sub in ("default", "global"):
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "缺少目标账号",
                        "用法：\n"
                        "- `/account default <账号名|编号>` — 设置全局默认账号（立即对所有未单独覆盖的对话生效）\n"
                        "- `/account default reset` — 恢复为 `config.yaml` 默认配置",
                    )
                )
            target_raw = " ".join(rest).strip()
            if target_raw.lower() in ("reset", "clear", "config", "none"):
                self.store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, None)
                effective_acct = await asyncio.to_thread(
                    self.runtime_info.resolve_effective_account,
                    session,
                    global_default_override=None,
                )
                self.store.append_audit_log(
                    actor_open_id=sender_open_id,
                    chat_id=chat_id,
                    action="slash_account_switch",
                    target=effective_acct.name,
                    status="ok",
                    detail={"scope": "global_reset", "effective_account": effective_acct.name},
                )
                session_note = (
                    f"\n- 注意：当前对话仍存在会话级覆盖 `{session.account_override}`，发送 `/account reset` 可同步跟随全局默认。"
                    if session.account_override
                    else ""
                )
                return CommandResponse(
                    card=build_info_card(
                        "👤 已恢复全局默认账号",
                        (
                            f"已清除运行时全局默认覆盖，全局默认恢复为 `config.yaml` 配置（`{self.settings.agy.binary}`）。"
                            f"{session_note}"
                        ),
                        template="green",
                    )
                )

            try:
                chosen = await asyncio.to_thread(self.runtime_info.resolve_account_choice, target_raw)
            except FeishuAgentError as exc:
                return CommandResponse(card=build_error_card("切换全局默认账号失败", str(exc)))

            self.store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, chosen.name)
            self.store.append_audit_log(
                actor_open_id=sender_open_id,
                chat_id=chat_id,
                action="slash_account_switch",
                target=chosen.name,
                status="ok",
                detail={"scope": "global", "binary": chosen.binary, "label": chosen.label},
            )
            session_note = (
                f"\n- 注意：当前对话此前单独指定了 `{session.account_override}`；"
                "如需本对话也跟随新全局默认，请发送 `/account reset`。"
                if session.account_override and session.account_override.lower() != chosen.name.lower()
                else "\n- 当前对话已即时生效，无需重启服务。"
            )
            return CommandResponse(
                card=build_info_card(
                    "👤 已热切换全局默认账号",
                    (
                        f"全局默认 `agy` 账号已切换为 **{chosen.markdown_label}**（持久化生效，无需重启）。"
                        f"{session_note}\n\n"
                        "发送 `/usage` 查看该账号剩余配额，或 `/usage all` 对比全部账号。"
                    ),
                    template="green",
                )
            )

        # Per-session hot switch (`/account <name|alias|index|label>`)
        target_raw = " ".join(args).strip()
        try:
            chosen = await asyncio.to_thread(self.runtime_info.resolve_account_choice, target_raw)
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("切换账号失败", str(exc)))

        updated = session.model_copy(update={"account_override": chosen.name})
        self.store.upsert_session(updated)
        self.store.append_audit_log(
            actor_open_id=sender_open_id,
            chat_id=chat_id,
            action="slash_account_switch",
            target=chosen.name,
            status="ok",
            detail={"scope": "session", "binary": chosen.binary, "label": chosen.label},
        )
        return CommandResponse(
            card=build_info_card(
                "👤 已热切换当前对话账号",
                (
                    f"当前对话后续回合将使用 **{chosen.markdown_label}** 运行（免重启，原对话上下文已保留）。\n\n"
                    "- 发送 `/usage` 查看该账号配额，`/usage all` 对比全部账号\n"
                    f"- 如需设为全局默认，发送 `/account default {chosen.name}`；恢复继承请发 `/account reset`"
                ),
                template="green",
            )
        )

    def _handle_compact(self, *, session: ChatSession, args: list[str]) -> CommandResponse:
        if not session.agy_conversation_id:
            return CommandResponse(
                card=build_info_card(
                    "🗜️ 暂无可压缩的上下文",
                    "当前会话尚未开始对话（没有绑定对话 ID），无需执行上下文压缩。",
                )
            )
        return CommandResponse(
            compact_conversation_id=session.agy_conversation_id,
            compact_instructions=" ".join(args).strip(),
        )

    def _resolve_target_goal(
        self,
        *,
        session_key: str,
        explicit_id: str | None,
        statuses: tuple[Literal["active", "paused", "completed", "failed", "cancelled"], ...],
    ) -> GoalTask | None:
        if explicit_id:
            return self.store.get_goal_task(explicit_id.strip())
        matches = self.store.list_goal_tasks(session_key=session_key, statuses=statuses, limit=1)
        if matches:
            return matches[0]
        # Fallback: if there is exactly one matching goal globally, target it for convenience
        global_matches = self.store.list_goal_tasks(statuses=statuses, limit=2)
        if len(global_matches) == 1:
            return global_matches[0]
        return None

    def _handle_goal(
        self,
        *,
        session_key: str,
        feishu_chat_id: str,
        sender_open_id: str,
        text: str,
        args: list[str],
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        cancel_turn: CancelTurnFn | None,
    ) -> CommandResponse:
        if not args or args[0].lower() in ("list", "ls", "status"):
            active_or_paused = self.store.list_goal_tasks(statuses=("active", "paused"), limit=20)
            goals = active_or_paused or self.store.list_goal_tasks(limit=10)
            return CommandResponse(
                card=build_goal_list_card(goals, current_session_key=session_key)
            )

        sub = args[0].lower()
        rest = args[1:]

        if sub in ("stop", "cancel", "off", "delete"):
            if rest and rest[0].lower() == "all":
                targets = self.store.list_goal_tasks(statuses=("active", "paused"), limit=50)
                if not targets:
                    return CommandResponse(
                        card=build_info_card("🎯 目标监督", "当前没有运行中或已暂停的目标任务。")
                    )
                for g in targets:
                    self.store.update_goal_task(g.goal_id, status="cancelled", last_note="用户批量停止")
                    if cancel_turn is not None:
                        cancel_turn(g.session_key)
                return CommandResponse(
                    card=build_info_card(
                        "🛑 已停止全部目标监督",
                        f"已停止 `{len(targets)}` 个目标任务："
                        + ", ".join(f"`{g.goal_id}`" for g in targets),
                        template="grey",
                    ),
                    updated_goal_ids=[g.goal_id for g in targets],
                )

            explicit_id = rest[0] if rest else None
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=explicit_id,
                statuses=("active", "paused"),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card(
                        "未找到要停止的目标",
                        "当前会话没有运行中/暂停中的目标；可发 `/goal list` 查看全部编号后执行 `/goal stop <编号>`。",
                    )
                )
            self.store.update_goal_task(target.goal_id, status="cancelled", last_note="用户手动停止")
            if cancel_turn is not None:
                cancel_turn(target.session_key)
            return CommandResponse(
                card=build_info_card(
                    "🛑 已停止目标监督",
                    f"已停止目标 **`{target.goal_id}`**（已累计巡检 `{target.iteration_count}` 轮）。",
                    template="grey",
                ),
                updated_goal_ids=[target.goal_id],
            )

        if sub == "pause":
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=rest[0] if rest else None,
                statuses=("active",),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card("未找到运行中的目标", "当前没有运行中的目标可暂停；发 `/goal list` 查看详情。")
                )
            self.store.update_goal_task(target.goal_id, status="paused", last_note="用户手动暂停")
            return CommandResponse(
                card=build_info_card(
                    "⏸ 已暂停目标监督",
                    f"目标 **`{target.goal_id}`** 已暂停定时巡检。\n发送 `/goal resume {target.goal_id}` 可随时恢复。",
                    template="orange",
                ),
                updated_goal_ids=[target.goal_id],
            )

        if sub == "resume":
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=rest[0] if rest else None,
                statuses=("paused",),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card("未找到已暂停的目标", "当前没有已暂停的目标可恢复；发 `/goal list` 查看详情。")
                )
            now_iso = iso_utc()
            self.store.update_goal_task(
                target.goal_id,
                status="active",
                consecutive_failures=0,
                next_run_at=now_iso,
                last_note="",
            )
            return CommandResponse(
                card=build_info_card(
                    "▶️ 已恢复目标监督",
                    f"目标 **`{target.goal_id}`** 已恢复，正在立即执行一次巡检…",
                    template="green",
                ),
                trigger_goal_id=target.goal_id,
                updated_goal_ids=[target.goal_id],
            )

        if sub in ("now", "run", "check"):
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=rest[0] if rest else None,
                statuses=("active", "paused"),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card("未找到目标任务", "当前会话没有活跃的目标任务；发 `/goal <目标描述>` 启动新目标。")
                )
            self.store.update_goal_task(
                target.goal_id,
                status="active",
                consecutive_failures=0,
                next_run_at=iso_utc(),
            )
            return CommandResponse(
                card=build_info_card(
                    "🔄 已触发立即巡检",
                    f"正在立刻执行目标 **`{target.goal_id}`** 的新一轮巡检…",
                    template="blue",
                ),
                trigger_goal_id=target.goal_id,
            )

        if sub in ("interval", "every") and (sub == "interval" or len(rest) == 1):
            if not rest:
                return CommandResponse(
                    card=build_error_card("缺少间隔参数", "用法：`/goal interval <间隔，如 5m / 30m / 1h> [goal_id]`")
                )
            new_sec = parse_duration_seconds(rest[0])
            if new_sec is None:
                return CommandResponse(
                    card=build_error_card("无效的时间间隔", f"无法解析间隔 `{rest[0]}`，示例：`5m`、`15m`、`1h`、`90s`。")
                )
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=rest[1] if len(rest) > 1 else None,
                statuses=("active", "paused"),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card("未找到目标任务", "当前会话没有活跃的目标任务。")
                )
            next_iso = iso_utc(utc_now() + timedelta(seconds=new_sec))
            self.store.update_goal_task(
                target.goal_id,
                interval_seconds=new_sec,
                next_run_at=next_iso if target.status == "active" else target.next_run_at,
            )
            return CommandResponse(
                card=build_info_card(
                    "⏱ 已更新巡检间隔",
                    f"目标 **`{target.goal_id}`** 默认巡检周期已调整为 **{format_duration_cn(new_sec)}**。",
                    template="green",
                ),
                updated_goal_ids=[target.goal_id],
            )

        if sub == "model":
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "缺少模型参数",
                        "用法：`/goal model <he|neon|default|模型ID> [goal_id]`\n"
                        "例如：`/goal model he`（例行巡检走 Helium XHigh），`/goal model default`（里程碑巡检恢复会话默认）。",
                    )
                )
            raw_model = rest[0].strip()
            new_model = resolve_goal_model_alias(raw_model)
            target = self._resolve_target_goal(
                session_key=session_key,
                explicit_id=rest[1] if len(rest) > 1 else None,
                statuses=("active", "paused"),
            )
            if target is None:
                return CommandResponse(
                    card=build_error_card("未找到目标任务", "当前会话没有活跃的目标任务。")
                )
            self.store.update_goal_task(target.goal_id, model_override=new_model)
            label = f"`{new_model}`" if new_model else "会话默认（随当前话题模型）"
            return CommandResponse(
                card=build_info_card(
                    "🤖 已更新巡检专用模型",
                    f"目标 **`{target.goal_id}`** 后续自动巡检将使用：{label}。\n"
                    "*(仅影响该目标的自动巡检回合，不影响当前话题的人工对话模型)*",
                    template="green",
                ),
                updated_goal_ids=[target.goal_id],
            )

        # Start a new persistent goal:
        # Supports `/goal <prompt>`, `/goal every <dur> <prompt>`, `/goal <dur> <prompt>`
        interval_seconds = DEFAULT_GOAL_INTERVAL_SECONDS
        raw_after_cmd = text.strip().split(None, 1)[1].strip() if len(text.strip().split(None, 1)) > 1 else ""
        goal_prompt = raw_after_cmd

        if sub == "every" and len(rest) >= 2:
            parsed_dur = parse_duration_seconds(rest[0])
            if parsed_dur is not None:
                interval_seconds = parsed_dur
                # Strip `every <dur>` cleanly while keeping remaining formatting
                after_every = raw_after_cmd.split(None, 2)
                goal_prompt = after_every[2].strip() if len(after_every) >= 3 else ""
        else:
            parsed_first = parse_duration_seconds(args[0])
            if parsed_first is not None and len(args) >= 2:
                interval_seconds = parsed_first
                after_dur = raw_after_cmd.split(None, 1)
                goal_prompt = after_dur[1].strip() if len(after_dur) >= 2 else ""

        if not goal_prompt:
            return CommandResponse(
                card=build_error_card(
                    "缺少目标描述",
                    "用法：`/goal [间隔，如 10m] <需要持续监督的目标说明>`\n"
                    "例如：`/goal 15m 盯着 gpu-node-a 上 cuda7 的训练，完训后发我结果`",
                )
            )

        existing = [
            t
            for t in self.store.list_goal_tasks(
                session_key=session_key,
                statuses=("active", "paused"),
                limit=50,
            )
            if t.task_kind == "goal"
        ]
        if existing:
            cur = existing[0]
            return CommandResponse(
                card=build_error_card(
                    "当前会话已有进行中的目标",
                    (
                        f"当前会话已绑定目标 **`{cur.goal_id}`**（状态：`{cur.status}`）：\n"
                        f"> {cur.goal_prompt[:140]}\n\n"
                        f"- 如需替换，请先发送 `/goal stop {cur.goal_id}`；\n"
                        "- 如需并行盯多个任务，直接在群里**新发一条消息开启独立话题**即可！"
                    ),
                )
            )

        created = self.store.create_goal_task(
            session_key=session_key,
            feishu_chat_id=feishu_chat_id,
            requester_open_id=sender_open_id,
            goal_prompt=goal_prompt,
            interval_seconds=interval_seconds,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            next_run_at=iso_utc(),
        )
        return CommandResponse(trigger_goal_id=created.goal_id)

    def _handle_remind(
        self,
        *,
        session_key: str,
        feishu_chat_id: str,
        sender_open_id: str,
        text: str,
        args: list[str],
        reply_to_message_id: str | None,
        reply_in_thread: bool,
        cancel_turn: CancelTurnFn | None,
    ) -> CommandResponse:
        if not args or args[0].lower() in ("list", "ls", "status"):
            active_or_paused = self.store.list_goal_tasks(statuses=("active", "paused"), limit=20)
            goals = active_or_paused or self.store.list_goal_tasks(limit=10)
            return CommandResponse(
                card=build_goal_list_card(goals, current_session_key=session_key)
            )

        if args[0].lower() in ("stop", "cancel", "delete", "off"):
            return self._handle_goal(
                session_key=session_key,
                feishu_chat_id=feishu_chat_id,
                sender_open_id=sender_open_id,
                text=text,
                args=["stop", *args[1:]],
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
                cancel_turn=cancel_turn,
            )

        time_token = args[0].strip()
        run_dt = parse_schedule_run_at(delay=time_token) or parse_schedule_run_at(run_at=time_token)
        if run_dt is None or len(args) < 2:
            return CommandResponse(
                card=build_error_card(
                    "提醒格式不正确",
                    "用法：`/remind <相对延迟或时刻> <提醒内容>`\n"
                    "- 示例 1：`/remind 30m 检查 gpu-node-a 的训练进度`\n"
                    "- 示例 2：`/remind 08:30 开组会`\n"
                    "- 提示：你也可以直接口头说「30分钟后帮我查一下 cuda7 完训了没并告诉我」，助手会自动设定定时任务并在到点后主动汇报！",
                )
            )

        raw_after_cmd = text.strip().split(None, 2)
        reminder_text = raw_after_cmd[2].strip() if len(raw_after_cmd) >= 3 else " ".join(args[1:]).strip()
        created = self.store.create_goal_task(
            session_key=session_key,
            feishu_chat_id=feishu_chat_id,
            requester_open_id=sender_open_id,
            goal_prompt=reminder_text,
            task_kind="reminder",
            interval_seconds=0,
            max_iterations=1,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            next_run_at=iso_utc(run_dt),
        )
        return CommandResponse(
            card=build_info_card(
                "⏰ 已设定定时提醒",
                (
                    f"- **编号**：`{created.goal_id}`\n"
                    f"- **触发时间**：`{format_iso_local(created.next_run_at)}`\n"
                    f"- **提醒内容**：{reminder_text}\n\n"
                    f"发送 `/remind cancel {created.goal_id}` 可随时取消。"
                ),
                template="green",
            )
        )

    async def _handle_context(
        self,
        *,
        chat_id: str,
        session: ChatSession,
        args: list[str],
        active_running: bool,
    ) -> CommandResponse:
        global_acct_override = self._global_account_override()
        if args:
            conv_ref = args[0].strip()
            try:
                summary = await asyncio.to_thread(
                    self.conversations_service.resolve_conversation,
                    conv_ref,
                )
                snapshot = await asyncio.to_thread(
                    self.runtime_info.inspect_context,
                    session,
                    conversation_id_override=summary.conversation_id,
                    global_account_override=global_acct_override,
                )
            except FeishuAgentError as exc:
                return CommandResponse(card=build_error_card("查询对话上下文失败", str(exc)))
            return CommandResponse(card=build_context_card(snapshot, external_target=True))

        pending = self.store.list_pending_approvals(chat_id)
        snapshot = await asyncio.to_thread(
            self.runtime_info.inspect_context,
            session,
            pending_count=len(pending),
            active_running=active_running,
            global_account_override=global_acct_override,
        )
        return CommandResponse(card=build_context_card(snapshot, external_target=False))

    async def _handle_model(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        session: ChatSession,
        args: list[str],
    ) -> CommandResponse:
        global_acct_override = self._global_account_override()
        effective_acct = await asyncio.to_thread(self._effective_account, session)
        if not args or args[0].strip().lower() in ("list", "ls", "refresh", "reload"):
            force_refresh = bool(args and args[0].strip().lower() in ("refresh", "reload"))
            models: list[AvailableModel] = []
            fetch_error: str | None = None
            try:
                models = await asyncio.to_thread(
                    self.runtime_info.list_models_for_account,
                    force_refresh=force_refresh,
                    binary=effective_acct.binary,
                )
            except FeishuAgentError as exc:
                fetch_error = str(exc)

            snapshot = await asyncio.to_thread(
                self.runtime_info.inspect_context,
                session,
                models=models,
                global_account_override=global_acct_override,
            )
            cli_default = await asyncio.to_thread(
                self.runtime_info.read_cli_default_model,
                account_name=effective_acct.name,
            )
            return CommandResponse(
                card=build_models_card(
                    effective_model=snapshot.effective_model,
                    config_model=self.settings.agy.model,
                    cli_default_model=cli_default,
                    models=models,
                    fetch_error=fetch_error,
                    session_key=chat_id,
                    requester_open_id=sender_open_id,
                )
            )

        requested = " ".join(args).strip()
        if requested.lower() in ("default", "reset", "clear", "none"):
            updated = session.model_copy(update={"model_override": None})
            self.store.upsert_session(updated)
            fallback_info = await asyncio.to_thread(
                self.runtime_info.resolve_effective_model,
                updated,
            )
            return CommandResponse(
                card=build_info_card(
                    "🧠 已恢复默认模型",
                    f"已清除会话级模型覆盖，当前恢复为默认模型：{fallback_info.label}（{fallback_info.source}）。",
                    template="green",
                )
            )

        try:
            canonical_id, display_name = await asyncio.to_thread(
                self.runtime_info.resolve_model_choice,
                requested,
            )
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("切换模型失败", str(exc)))

        updated = session.model_copy(update={"model_override": canonical_id})
        self.store.upsert_session(updated)
        label = (
            f"**{display_name}** (`{canonical_id}`)"
            if display_name and display_name.lower() != canonical_id.lower()
            else f"**`{canonical_id}`**"
        )
        return CommandResponse(
            card=build_info_card(
                "🧠 已设置会话模型",
                f"当前会话后续回合将使用模型：{label}。\n发送 `/model` 查看全部可用模型，或 `/model default` 恢复默认。",
                template="green",
            )
        )

    def _handle_conv(
        self,
        *,
        chat_id: str,
        session: ChatSession,
        text: str,
        args: list[str],
    ) -> CommandResponse:
        if not args:
            return self._handle_conv_list(session=session, query="")

        sub = args[0].lower()
        rest = args[1:]

        if sub == "list":
            return self._handle_conv_list(session=session, query=" ".join(rest).strip())

        if sub == "show":
            return self._handle_conv_show(rest)

        if sub in ("attach", "use", "resume"):
            return self._handle_conv_attach(session=session, args=rest)

        if sub in ("detach", "reset", "new"):
            self.store.clear_session_conversation(chat_id)
            return CommandResponse(
                card=build_info_card(
                    "🔌 已断开本机对话挂载",
                    "当前飞书会话已恢复为全新独立上下文（下次发消息将创建新对话）。",
                    template="green",
                )
            )

        if sub == "send":
            return self._handle_conv_send(text=text, args=rest)

        # Convenience: `/conv <keyword>` searches conversations directly
        return self._handle_conv_list(session=session, query=" ".join(args).strip())

    def _handle_conv_list(self, *, session: ChatSession, query: str) -> CommandResponse:
        try:
            items = self.conversations_service.list_conversations(query=query, limit=15)
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("无法读取本机对话列表", str(exc)))

        if not items:
            hint = f"未找到匹配关键词 `{query}` 的本机对话。" if query else "本机暂无可访问的 Antigravity 对话。"
            return CommandResponse(card=build_info_card("💬 本机 Antigravity 对话", hint))

        header_note = f"搜索关键词：`{query}`（显示最新 {len(items)} 条）\n\n" if query else f"最近活跃的 **{len(items)}** 条本机 `agy` / Antigravity App 对话：\n\n"
        lines = [header_note]
        for item in items:
            badge = "🟢" if item.status == "active" else "⚪"
            attached = " 📌*(当前已接入)*" if item.conversation_id == session.agy_conversation_id else ""
            tmux_tag = f" · 🖥️ `{item.tmux_pane}`" if item.tmux_pane else ""
            title = item.title.replace("\n", " ").strip()
            lines.append(
                f"- {badge} `{item.short_id}`{attached} **{title}**\n"
                f"  `{item.modified}` · {item.status} · {item.size or item.source}{tmux_tag}"
            )
        lines.append(
            "\n**快捷用法：**\n"
            "- 查看记录：`/conv show <ID前缀> [轮数]`\n"
            "- 接入续聊：`/conv attach <ID前缀>`（后续消息直达该对话）\n"
            "- 单次发送：`/conv send <ID前缀> <消息内容>`"
        )
        return CommandResponse(card=build_info_card("💬 本机 Antigravity 对话", "\n".join(lines)))

    def _handle_conv_show(self, args: list[str]) -> CommandResponse:
        if not args:
            return CommandResponse(
                card=build_error_card(
                    "缺少对话 ID 前缀",
                    "用法：`/conv show <ID前缀> [最近轮数，默认6]`\n先发送 `/conv list` 查看本机对话 ID。",
                )
            )
        conv_ref = args[0].strip()
        last_n = 6
        if len(args) >= 2:
            try:
                last_n = max(1, min(30, int(args[1])))
            except ValueError:
                return CommandResponse(
                    card=build_error_card("参数错误", f"轮数必须是整数，收到：`{args[1]}`")
                )
        try:
            transcript = self.conversations_service.read_conversation(
                conv_ref,
                last_n_turns=last_n,
                max_chars=16000,
            )
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("读取本机对话失败", str(exc)))

        meta = (
            f"**标题**：{transcript.title}\n"
            f"**对话 ID**：`{transcript.conversation_id}`\n"
            f"**状态**：`{transcript.status}` · 更新：`{transcript.modified}` · "
            f"显示最近 `{transcript.returned_messages}/{transcript.total_messages}` 条消息\n\n---\n\n"
        )
        body = transcript.markdown or "_(该对话暂无可展示的文本消息)_"
        return CommandResponse(
            card=build_info_card(f"📜 对话记录 · {transcript.short_id}", meta + body)
        )

    def _handle_conv_attach(self, *, session: ChatSession, args: list[str]) -> CommandResponse:
        if not args:
            return CommandResponse(
                card=build_error_card(
                    "缺少对话 ID 前缀",
                    "用法：`/conv attach <ID前缀>` 或 `/resume <ID前缀>`\n先发送 `/conv list` 查看可用 ID。",
                )
            )
        try:
            summary = self.conversations_service.resolve_conversation(args[0].strip())
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("接入对话失败", str(exc)))

        updated = session.model_copy(update={"agy_conversation_id": summary.conversation_id})
        self.store.upsert_session(updated)
        return CommandResponse(
            card=build_info_card(
                "🔗 已接入本机 Antigravity 对话",
                (
                    f"- **目标对话**：**{summary.title}**\n"
                    f"- **完整 ID**：`{summary.conversation_id}`\n"
                    f"- **状态 / 时间**：`{summary.status}` · `{summary.modified}`\n\n"
                    "接下来你直接发送的消息都会继续写入该本机对话（与本机 `agy` / Antigravity App 共享上下文）。\n"
                    "发送 `/conv detach` 或 `/new` 可随时断开。"
                ),
                template="green",
            )
        )

    def _handle_conv_send(self, *, text: str, args: list[str]) -> CommandResponse:
        if not self.settings.conversations.enabled or not self.settings.conversations.allow_send:
            return CommandResponse(
                card=build_error_card(
                    "发送权限未开启",
                    "当前配置禁止向本机对话发送消息（`conversations.allow_send=false`）。",
                )
            )
        if len(args) < 2:
            return CommandResponse(
                card=build_error_card(
                    "参数不足",
                    "用法：`/conv send <ID前缀> <要发送的消息内容>`\n示例：`/conv send 509fe88e 请总结一下当前进度`",
                )
            )
        conv_ref = args[0].strip()
        # Extract verbatim message after `<cmd> send <conv_ref>` preserving newlines and spacing
        parts = text.strip().split(maxsplit=3)
        raw_message = parts[3].strip() if len(parts) >= 4 else " ".join(args[1:]).strip()
        if not raw_message:
            return CommandResponse(
                card=build_error_card("消息内容为空", "请提供要发送到目标对话的消息内容。")
            )
        try:
            summary = self.conversations_service.resolve_conversation(conv_ref)
        except FeishuAgentError as exc:
            return CommandResponse(card=build_error_card("找不到目标对话", str(exc)))

        return CommandResponse(
            send_to_conversation_id=summary.conversation_id,
            send_to_conversation_title=summary.title,
            send_prompt=raw_message,
        )

    def _handle_autoapprove(self, *, session: ChatSession, args: list[str]) -> CommandResponse:
        if not args:
            global_cfg = ", ".join(self.settings.feishu.auto_approve_actions) or "off"
            current = session.auto_approve_mode or f"继承全局 ({global_cfg})"
            return CommandResponse(
                card=build_info_card(
                    "⚡ 免审批策略设置",
                    (
                        f"- **当前会话生效策略**：`{current}`\n"
                        f"- **全局默认策略**：`{global_cfg}`\n\n"
                        "**可用模式：**\n"
                        "- `/autoapprove on`（或 `all`）— 全部高风险操作（移动、替换、删除）直接执行\n"
                        "- `/autoapprove move` — 仅云盘文件移动直接执行，删除与文档覆写继续二次审批\n"
                        "- `/autoapprove off` — 强制所有高风险操作都走审批确认\n"
                        "- `/autoapprove default` — 恢复继承 `config.yaml` 全局默认"
                    ),
                )
            )

        mode = args[0].strip().lower()
        if mode in ("default", "reset"):
            updated = session.model_copy(update={"auto_approve_mode": None})
            self.store.upsert_session(updated)
            global_cfg = ", ".join(self.settings.feishu.auto_approve_actions) or "off"
            return CommandResponse(
                card=build_info_card(
                    "⚡ 已恢复默认免审批策略",
                    f"已清除会话覆盖，当前继承全局策略：`{global_cfg}`。",
                    template="green",
                )
            )
        if mode in ("on", "all"):
            norm = "all"
            desc = "**全部直接执行**（云盘移动、删除与文档替换/删除均不再弹审批卡片，仍完整记录审计日志）"
        elif mode == "move":
            norm = "move"
            desc = "**云盘移动免审批**（`move_drive_file` 直接执行；删除与文档覆写仍需确认）"
        elif mode == "off":
            norm = "off"
            desc = "**严格二次审批**（所有高风险操作均需点击卡片或 `/confirm` 确认）"
        else:
            return CommandResponse(
                card=build_error_card(
                    "无效的免审批模式",
                    f"不支持的参数 `{args[0]}`。\n可选：`on` / `all`、`move`、`off`、`default`。",
                )
            )

        updated = session.model_copy(update={"auto_approve_mode": norm})
        self.store.upsert_session(updated)
        return CommandResponse(
            card=build_info_card("⚡ 已更新免审批策略", f"当前会话已切换为：{desc}", template="green")
        )

    def _handle_approvals(self, chat_id: str) -> CommandResponse:
        pending = self.store.list_pending_approvals(chat_id)
        if not pending:
            return CommandResponse(
                card=build_info_card("🛡️ 待审批高风险修改", "当前会话没有待审批的高风险修改。")
            )

        lines = [f"当前共有 **{len(pending)}** 条待审批操作：\n"]
        for apr in pending[:25]:
            lines.append(
                f"- **`{apr.approval_id}`** | `{apr.action_type}` | {apr.doc_label}\n"
                f"  摘要：{apr.summary}\n"
                f"  命令：`/confirm {apr.approval_id}` 或 `/cancel {apr.approval_id}`"
            )
        if len(pending) > 25:
            lines.append(f"\n… 其余 {len(pending) - 25} 条已省略。")
        lines.append("\n💡 一键批量处理：发送 **`/confirm all`** 全部执行，或 **`/cancel all`** 全部取消。")
        return CommandResponse(
            card=build_info_card("🛡️ 待审批高风险修改", "\n".join(lines), template="orange")
        )

    async def _handle_confirm(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        args: list[str],
        resolve_approval: ResolveApprovalFn | None,
        resolve_all_approvals: ResolveAllApprovalsFn | None,
    ) -> CommandResponse:
        if not args:
            return CommandResponse(
                card=build_error_card(
                    "缺少审批编号",
                    "用法：`/confirm <approval_id>` 或 `/confirm all`（批量执行全部待审批项）\n"
                    "发送 `/approvals` 查看当前所有待审批编号。",
                )
            )
        approval_id = args[0].strip()
        if approval_id.lower() == "all":
            if resolve_all_approvals is None:
                return CommandResponse(
                    card=build_error_card("内部配置错误", "当前批量审批执行器未就绪。")
                )
            resolved_list = await resolve_all_approvals(chat_id, sender_open_id, "approve")
            if not resolved_list:
                return CommandResponse(
                    card=build_info_card("ℹ️ 无待审批项", "当前会话没有待执行的审批请求。")
                )
            return CommandResponse(card=build_batch_approval_resolved_card(resolved_list))

        if resolve_approval is None:
            return CommandResponse(
                card=build_error_card("内部配置错误", "当前审批执行器未就绪。")
            )
        try:
            resolved = await resolve_approval(approval_id, sender_open_id, "approve")
            return CommandResponse(card=build_approval_resolved_card(resolved))
        except ApprovalError as exc:
            return CommandResponse(card=build_error_card("审批确认失败", str(exc)))

    async def _handle_cancel(
        self,
        *,
        chat_id: str,
        sender_open_id: str,
        args: list[str],
        resolve_approval: ResolveApprovalFn | None,
        resolve_all_approvals: ResolveAllApprovalsFn | None,
        cancel_turn: CancelTurnFn | None,
    ) -> CommandResponse:
        if args:
            approval_id = args[0].strip()
            if approval_id.lower() == "all":
                if resolve_all_approvals is None:
                    return CommandResponse(
                        card=build_error_card("内部配置错误", "当前批量审批执行器未就绪。")
                    )
                resolved_list = await resolve_all_approvals(chat_id, sender_open_id, "cancel")
                if not resolved_list:
                    return CommandResponse(
                        card=build_info_card("ℹ️ 无待审批项", "当前会话没有待取消的审批请求。")
                    )
                return CommandResponse(card=build_batch_approval_resolved_card(resolved_list))

            if resolve_approval is None:
                return CommandResponse(
                    card=build_error_card("内部配置错误", "当前审批执行器未就绪。")
                )
            try:
                resolved = await resolve_approval(approval_id, sender_open_id, "cancel")
                return CommandResponse(card=build_approval_resolved_card(resolved))
            except ApprovalError as exc:
                return CommandResponse(card=build_error_card("取消审批失败", str(exc)))

        if cancel_turn is not None and cancel_turn(chat_id):
            return CommandResponse(
                card=build_info_card(
                    "🛑 正在中断当前任务",
                    "已向正在运行的 Antigravity 任务发送取消信号，请稍候。",
                    template="orange",
                )
            )
        return CommandResponse(
            card=build_info_card(
                "ℹ️ 当前无运行中任务",
                "本会话当前没有正在执行的任务。如需取消待审批修改，请使用 `/cancel <approval_id>` 或 `/cancel all`。",
                template="grey",
            )
        )

    # ------------------------------------------------------------------
    # Group Policy (`/group`) & Per-Member RBAC (`/role`, `/members`)
    # ------------------------------------------------------------------
    def _effective_group_policy(self, feishu_chat_id: str) -> tuple[GroupPolicyConfig, dict[str, Any]]:
        rt_override = self.store.get_group_policy_override(feishu_chat_id)
        policy = self.settings.get_group_policy(feishu_chat_id, runtime_override=rt_override)
        return (policy if policy is not None else GroupPolicyConfig()), rt_override

    def _effective_group_session_scope(
        self, policy: GroupPolicyConfig
    ) -> Literal["chat", "thread", "hybrid"]:
        if policy.session_scope in ("chat", "thread", "hybrid"):
            return policy.session_scope
        return self.settings.feishu.group_session_scope

    def _resolve_member_name_sync(
        self,
        feishu_chat_id: str,
        open_id: str,
        *,
        fallback_name: str = "",
        policy: GroupPolicyConfig | None = None,
    ) -> str:
        clean_oid = (open_id or "").strip()
        if not clean_oid:
            return fallback_name
        if policy is not None:
            mcfg = policy.members.get(clean_oid)
            if mcfg is not None and mcfg.display_name.strip():
                return mcfg.display_name.strip()
        global_m = self.settings.feishu.members.get(clean_oid)
        if global_m is not None and global_m.display_name.strip():
            return global_m.display_name.strip()
        cached = self.store.get_cached_user_name(clean_oid)
        if cached:
            return cached
        return (fallback_name or "").strip() or mask_open_id(clean_oid)

    @staticmethod
    def _summarize_member_caps(perms: EffectivePermissions | None) -> str:
        if perms is None:
            return ""
        if perms.is_admin:
            return "全部权限"
        enabled = [
            CAPABILITY_SHORT_LABELS[f]
            for f in CAPABILITY_FIELDS
            if f != "can_chat" and getattr(perms, f, False)
        ]
        if not enabled:
            return "仅群聊"
        return ", ".join(f"`{c}`" for c in enabled[:5]) + (
            f" +{len(enabled) - 5}" if len(enabled) > 5 else ""
        )

    def _list_bot_chats_safe(self) -> dict[str, dict[str, Any]]:
        """Best-effort lookup of groups the bot has joined (gracefully empty on error/missing client)."""
        if self.client is None:
            return {}
        list_fn = getattr(self.client, "list_bot_chats", None)
        if not callable(list_fn):
            return {}
        try:
            raw = list_fn(page_size=50, max_pages=2)
        except TypeError:
            try:
                raw = list_fn()
            except Exception:
                return {}
        except Exception:
            return {}
        out: dict[str, dict[str, Any]] = {}
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("chat_id") or "").strip()
                if cid and cid != "*":
                    out[cid] = item
        return out

    def _effective_default_member_can_use_local_files(self, policy: GroupPolicyConfig) -> bool:
        perms = build_effective_permissions(
            policy.default_member_role,
            overrides=policy.default_member_overrides,
        )
        return bool(perms.can_use_local_files)

    def _build_managed_group_summary(
        self,
        feishu_chat_id: str,
        *,
        bot_chats: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        policy, _ = self._effective_group_policy(feishu_chat_id)
        bot_entry = (bot_chats or {}).get(feishu_chat_id) or {}
        name = policy.name.strip() or str(bot_entry.get("name") or "").strip()
        eff_ws = policy.workspace or self.settings.workspaces.default
        return {
            "chat_id": feishu_chat_id,
            "name": name,
            "file_scope": policy.file_scope,
            "workspace": policy.workspace,
            "effective_workspace": eff_ws,
            "allowed_paths": list(policy.allowed_paths),
            "enforce_scope_for_admins": policy.enforce_scope_for_admins,
            "allow_all_members": policy.allow_all_members,
            "default_member_role": policy.default_member_role,
            "default_member_can_use_local_files": self._effective_default_member_can_use_local_files(
                policy
            ),
            "context_enabled": policy.context_enabled,
            "session_scope": self._effective_group_session_scope(policy),
            "cached_messages_count": self.store.count_group_messages(feishu_chat_id),
        }

    def list_managed_groups_sync(
        self,
        *,
        actor_open_id: str = "",
        allow_unfiltered: bool = False,
    ) -> list[dict[str, Any]]:
        """Collect all known/joined groups merged from Feishu API, config, and SQLite.

        Fails closed (returns `[]`) when `actor_open_id` is empty unless `allow_unfiltered=True`
        is explicitly requested by a trusted internal caller.
        """
        clean_actor = (actor_open_id or "").strip()
        if not clean_actor and not allow_unfiltered:
            return []

        bot_chats = self._list_bot_chats_safe()
        chat_ids: set[str] = set(bot_chats.keys())
        for cid in self.settings.feishu.groups:
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)
        for cid in self.settings.feishu.allowed_chat_ids:
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)
        for cid in self.store.list_known_group_chat_ids():
            clean = str(cid or "").strip()
            if clean and clean != "*":
                chat_ids.add(clean)

        is_global = bool(clean_actor and self.settings.is_global_admin(clean_actor))
        summaries: list[dict[str, Any]] = []
        for cid in sorted(chat_ids):
            if not allow_unfiltered and not is_global:
                rt = self.store.get_group_policy_override(cid)
                perms = self.settings.resolve_member_permissions(
                    clean_actor,
                    chat_id=cid,
                    chat_type="group",
                    runtime_group_override=rt,
                )
                if perms is None or not perms.can_admin_commands:
                    continue
            summaries.append(self._build_managed_group_summary(cid, bot_chats=bot_chats))

        summaries.sort(
            key=lambda g: (
                0 if g["name"] else 1,
                g["name"].lower(),
                g["chat_id"],
            )
        )
        return summaries

    def resolve_group_target_sync(
        self,
        query: str,
        *,
        actor_open_id: str = "",
    ) -> tuple[str | None, list[dict[str, Any]], list[dict[str, Any]]]:
        """Resolve `<chat_id_or_name>` against managed groups.

        Returns `(matched_chat_id, ambiguous_candidates, all_groups)`.
        """
        clean = (query or "").strip()
        groups = self.list_managed_groups_sync(actor_open_id=actor_open_id)
        if not clean:
            return None, [], groups

        for g in groups:
            if g["chat_id"] == clean:
                return g["chat_id"], [], groups

        q_low = clean.lower()
        exact = [g for g in groups if g["name"] and g["name"].lower() == q_low]
        if len(exact) == 1:
            return exact[0]["chat_id"], [], groups
        if len(exact) > 1:
            return None, exact, groups

        partial = [g for g in groups if g["name"] and q_low in g["name"].lower()]
        if len(partial) == 1:
            return partial[0]["chat_id"], [], groups
        if len(partial) > 1:
            return None, partial, groups

        if clean.startswith("oc_") and len(clean) >= 5:
            return clean, [], groups
        return None, [], groups

    def build_managed_groups_card_sync(
        self,
        *,
        actor_open_id: str = "",
        status_note: str = "",
        menu_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        groups = self.list_managed_groups_sync(actor_open_id=actor_open_id)
        return build_managed_groups_card(
            groups=groups,
            status_note=status_note,
            menu_ctx=menu_ctx,
        )

    def build_group_policy_card_sync(
        self,
        feishu_chat_id: str,
        *,
        status_note: str = "",
        menu_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        policy, _ = self._effective_group_policy(feishu_chat_id)
        eff_scope = self._effective_group_session_scope(policy)
        eff_mention = (
            policy.require_mention
            if policy.require_mention is not None
            else self.settings.feishu.require_group_mention
        )
        eff_ws = policy.workspace or self.settings.workspaces.default
        cached_count = self.store.count_group_messages(feishu_chat_id)
        group_name = policy.name.strip()
        if not group_name:
            bot_entry = self._list_bot_chats_safe().get(feishu_chat_id) or {}
            group_name = str(bot_entry.get("name") or "").strip()
        eff_member_files = self._effective_default_member_can_use_local_files(policy)
        return build_group_policy_card(
            chat_id=feishu_chat_id,
            policy=policy,
            effective_session_scope=eff_scope,
            effective_require_mention=eff_mention,
            effective_workspace=eff_ws,
            cached_messages_count=cached_count,
            global_admins_count=len(self.settings.feishu.allowed_open_ids),
            status_note=status_note,
            menu_ctx=menu_ctx,
            available_workspaces=sorted(self.settings.workspaces.items.keys()),
            group_name=group_name,
            default_member_can_use_local_files=eff_member_files,
        )

    def build_group_members_card_sync(
        self,
        feishu_chat_id: str,
        *,
        status_note: str = "",
        menu_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        policy, rt_override = self._effective_group_policy(feishu_chat_id)
        eff_scope = self._effective_group_session_scope(policy)
        cached_count = self.store.count_group_messages(feishu_chat_id)

        ordered_oids: list[str] = []
        speaker_names: dict[str, str] = {}

        def _add_oid(oid: str, name: str = "") -> None:
            clean = (oid or "").strip()
            if not clean:
                return
            if clean not in ordered_oids:
                ordered_oids.append(clean)
            if name and clean not in speaker_names:
                speaker_names[clean] = name.strip()

        for oid in self.settings.feishu.allowed_open_ids:
            _add_oid(oid)
        for oid in policy.admins:
            _add_oid(oid)
        for oid, mcfg in policy.members.items():
            _add_oid(oid, mcfg.display_name)
        for oid, mcfg in self.settings.feishu.members.items():
            _add_oid(oid, mcfg.display_name)
        for oid in policy.blocked_open_ids:
            _add_oid(oid)
        for sp in self.store.list_recent_group_speakers(feishu_chat_id, limit=15):
            _add_oid(str(sp.get("open_id") or ""), str(sp.get("display_name") or ""))

        member_rows: list[dict[str, Any]] = []
        for oid in ordered_oids:
            is_global_admin = self.settings.is_global_admin(oid)
            is_blocked = oid in policy.blocked_open_ids
            perms = self.settings.resolve_member_permissions(
                oid,
                chat_id=feishu_chat_id,
                chat_type="group",
                runtime_group_override=rt_override,
            )
            display_name = self._resolve_member_name_sync(
                feishu_chat_id,
                oid,
                fallback_name=speaker_names.get(oid, ""),
                policy=policy,
            )
            member_rows.append(
                {
                    "open_id": oid,
                    "display_name": display_name,
                    "role": perms.role if perms is not None else "none",
                    "is_global_admin": is_global_admin,
                    "is_blocked": is_blocked,
                    "caps_summary": self._summarize_member_caps(perms) if not is_blocked else "",
                }
            )

        return build_group_members_card(
            chat_id=feishu_chat_id,
            policy=policy,
            effective_session_scope=eff_scope,
            cached_messages_count=cached_count,
            member_rows=member_rows,
            status_note=status_note,
            menu_ctx=menu_ctx,
        )

    def build_member_role_card_sync(
        self,
        feishu_chat_id: str,
        target_open_id: str,
        *,
        display_name: str = "",
        status_note: str = "",
        menu_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_oid = (target_open_id or "").strip()
        policy, rt_override = self._effective_group_policy(feishu_chat_id)
        is_global_admin = self.settings.is_global_admin(clean_oid)
        is_blocked = clean_oid in policy.blocked_open_ids
        is_group_admin = clean_oid in policy.admins
        perms = self.settings.resolve_member_permissions(
            clean_oid,
            chat_id=feishu_chat_id,
            chat_type="group",
            runtime_group_override=rt_override,
        )
        resolved_name = self._resolve_member_name_sync(
            feishu_chat_id,
            clean_oid,
            fallback_name=display_name,
            policy=policy,
        )
        return build_member_role_card(
            chat_id=feishu_chat_id,
            target_open_id=clean_oid,
            display_name=resolved_name,
            permissions=perms,
            is_global_admin=is_global_admin,
            is_group_admin=is_group_admin,
            is_blocked=is_blocked,
            status_note=status_note,
            menu_ctx=menu_ctx,
        )

    @staticmethod
    def _update_delta_lists(
        override: dict[str, Any],
        *,
        add_key: str,
        remove_key: str,
        item: str,
        mode: Literal["add", "remove", "clear"],
    ) -> None:
        adds = [str(x).strip() for x in (override.get(add_key) or []) if str(x).strip()]
        removes = [str(x).strip() for x in (override.get(remove_key) or []) if str(x).strip()]
        adds = [x for x in adds if x != item]
        removes = [x for x in removes if x != item]
        if mode == "add":
            adds.append(item)
        elif mode == "remove":
            removes.append(item)
        if adds:
            override[add_key] = adds
        else:
            override.pop(add_key, None)
        if removes:
            override[remove_key] = removes
        else:
            override.pop(remove_key, None)

    def apply_group_toggle(
        self,
        feishu_chat_id: str,
        field_name: str,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        policy, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        if field_name == "allow_all_members":
            new_val = not policy.allow_all_members
            updated["allow_all_members"] = new_val
            note = f"全员可 @ 已{'开启' if new_val else '关闭'}"
        elif field_name == "context_enabled":
            new_val = not policy.context_enabled
            updated["context_enabled"] = new_val
            note = f"群上下文记忆已{'开启' if new_val else '关闭'}"
        elif field_name == "session_scope":
            cur_scope = self._effective_group_session_scope(policy)
            new_scope = _SESSION_SCOPE_TOGGLE_CYCLE.get(cur_scope, "hybrid")
            updated["session_scope"] = new_scope
            note = f"会话范围已切换为 {format_session_scope_badge(new_scope)}"
        elif field_name == "require_mention":
            cur_req = (
                policy.require_mention
                if policy.require_mention is not None
                else self.settings.feishu.require_group_mention
            )
            new_req = not cur_req
            updated["require_mention"] = new_req
            note = f"必须 @机器人 已{'开启' if new_req else '关闭'}"
        elif field_name == "enforce_scope_for_admins":
            new_val = not policy.enforce_scope_for_admins
            updated["enforce_scope_for_admins"] = new_val
            note = f"群内管理员同受限已{'开启' if new_val else '关闭'}"
        elif field_name == "default_member_can_use_local_files":
            cur_val = self._effective_default_member_can_use_local_files(policy)
            new_val = not cur_val
            dmo = dict(updated.get("default_member_overrides") or {})
            dmo["can_use_local_files"] = new_val
            updated["default_member_overrides"] = dmo
            note = f"默认成员可读工作区已{'开启' if new_val else '关闭'}"
        else:
            return False, f"不支持的群配置项：{field_name}"

        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target=field_name,
            status="ok",
            detail={"field": field_name, "value": updated.get(field_name, updated.get("default_member_overrides"))},
        )
        return True, note

    def apply_group_session_scope(
        self,
        feishu_chat_id: str,
        raw_scope: str,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        normalized = normalize_group_session_scope(raw_scope)
        if normalized is None:
            return (
                False,
                f"无效的会话范围 `{raw_scope}`，可选：hybrid（主对话+子话题）/ chat（仅主对话）/ thread（全话题隔离）/ inherit。",
            )
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        updated["session_scope"] = normalized
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="session_scope",
            status="ok",
            detail={"session_scope": normalized},
        )
        if not normalized:
            return True, "会话范围已恢复继承全局默认"
        return True, f"会话范围已设为 {format_session_scope_badge(normalized)}"

    def apply_group_file_scope(
        self,
        feishu_chat_id: str,
        raw_scope: str,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        cleaned = (raw_scope or "").strip().lower()
        if cleaned in ("inherit", "default", "clear", "reset"):
            cleaned = ""
        if cleaned not in ("", "none", "workspace_ro", "workspace_rw", "unrestricted"):
            return (
                False,
                f"无效的文件访问范围 `{raw_scope}`，可选：none / workspace_ro / workspace_rw / unrestricted / inherit。",
            )
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        updated["file_scope"] = cleaned
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="file_scope",
            status="ok",
            detail={"file_scope": cleaned},
        )
        badge = format_file_scope_badge(cleaned)
        label = f"`{cleaned}` ({badge})" if cleaned else "默认继承"
        return True, f"本群文件访问范围已设为 {label}"

    def apply_group_workspace(
        self,
        feishu_chat_id: str,
        raw_workspace: str,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        ws_name = (raw_workspace or "").strip()
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        if ws_name.lower() in ("", "clear", "default", "reset"):
            updated["workspace"] = ""
            note = "群绑定工作区已清除，恢复继承全局默认"
            target_val = ""
        else:
            if ws_name not in self.settings.workspaces.items:
                avail = ", ".join(f"`{k}`" for k in sorted(self.settings.workspaces.items)) or "(无)"
                return False, f"工作区 `{ws_name}` 不在白名单中，可用：{avail}"
            updated["workspace"] = ws_name
            note = f"群绑定工作区已设为 `{ws_name}`"
            target_val = ws_name
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="workspace",
            status="ok",
            detail={"workspace": target_val},
        )
        return True, note

    def apply_group_allowed_paths(
        self,
        feishu_chat_id: str,
        raw_paths: list[str],
        *,
        actor_open_id: str,
        require_existing: bool = True,
    ) -> tuple[bool, str]:
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        if not raw_paths or (
            len(raw_paths) == 1
            and raw_paths[0].strip().lower() in ("clear", "reset", "none")
        ):
            updated["allowed_paths"] = []
            self.store.set_group_policy_override(feishu_chat_id, updated)
            self.store.append_audit_log(
                actor_open_id=actor_open_id or "unknown",
                chat_id=feishu_chat_id,
                action="rbac_group_update",
                target="allowed_paths",
                status="ok",
                detail={"allowed_paths": []},
            )
            return True, "已清除自定义允许路径，恢复使用群绑定工作区"

        try:
            validated = validate_group_allowed_paths(raw_paths, require_existing=require_existing)
        except ValueError as exc:
            return False, str(exc)
        if not validated:
            return False, "未提供有效的目录路径，如需清除请使用 `/group paths clear`。"
        updated["allowed_paths"] = validated
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="allowed_paths",
            status="ok",
            detail={"allowed_paths": validated},
        )
        joined = "、".join(f"`{p}`" for p in validated[:3])
        extra = f" 等 {len(validated)} 个目录" if len(validated) > 3 else ""
        return True, f"已设置自定义允许路径：{joined}{extra}"

    def apply_group_admin_scope(
        self,
        feishu_chat_id: str,
        enabled: bool,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        updated["enforce_scope_for_admins"] = bool(enabled)
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="enforce_scope_for_admins",
            status="ok",
            detail={"enforce_scope_for_admins": bool(enabled)},
        )
        return True, f"群内管理员同受限已{'开启' if enabled else '关闭'}"

    def apply_group_member_files(
        self,
        feishu_chat_id: str,
        enabled: bool,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        dmo = dict(updated.get("default_member_overrides") or {})
        dmo["can_use_local_files"] = bool(enabled)
        updated["default_member_overrides"] = dmo
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="default_member_can_use_local_files",
            status="ok",
            detail={"can_use_local_files": bool(enabled)},
        )
        return True, f"默认成员可读工作区已{'开启' if enabled else '关闭'}"

    def apply_group_default_role(
        self,
        feishu_chat_id: str,
        raw_role: str,
        *,
        actor_open_id: str,
    ) -> tuple[bool, str]:
        role = ROLE_ALIASES.get((raw_role or "").strip().lower())
        if role is None:
            return (
                False,
                f"无效的角色 `{raw_role}`，可选：管理员 (admin) / 信任成员 (trusted_member) / 普通成员 (member) / 只读成员 (readonly)。",
            )
        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        updated["default_member_role"] = role
        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_group_update",
            target="default_member_role",
            status="ok",
            detail={"default_member_role": role},
        )
        return True, f"默认成员角色已设为 {format_role_name(role)}"

    def apply_member_preset(
        self,
        feishu_chat_id: str,
        target_open_id: str,
        raw_preset: str,
        *,
        actor_open_id: str,
        display_name: str = "",
    ) -> tuple[bool, str]:
        clean_oid = (target_open_id or "").strip()
        preset = (raw_preset or "").strip().lower()
        if not clean_oid:
            return False, "无效的目标成员 open_id。"
        if self.settings.is_global_admin(clean_oid):
            return False, "无法修改全局超级管理员（config.yaml allowed_open_ids）的权限。"

        normalized_role = ROLE_ALIASES.get(preset)
        if clean_oid == actor_open_id and (
            preset in ("block", "reset")
            or (normalized_role is not None and normalized_role != "admin")
        ):
            return False, "为防止误锁管理权限，不支持对自己降权、封禁或重置。"

        _, rt_override = self._effective_group_policy(feishu_chat_id)
        updated = dict(rt_override)
        members_map: dict[str, Any] = dict(updated.get("members") or {})
        clean_name = (display_name or "").strip()
        if clean_name and not clean_name.startswith("ou_"):
            self.store.set_cached_user_name(clean_oid, clean_name)
        target_subject = (
            f" {clean_name} " if (clean_name and not clean_name.startswith("ou_")) else "该成员"
        )

        if preset == "block":
            self._update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=clean_oid,
                mode="add",
            )
            note = "已封禁该成员在本群触发机器人"
        elif preset == "unblock":
            self._update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=clean_oid,
                mode="remove",
            )
            note = "已解除该成员的群内封禁"
        elif preset == "reset":
            self._update_delta_lists(
                updated,
                add_key="admins_add",
                remove_key="admins_remove",
                item=clean_oid,
                mode="clear",
            )
            self._update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=clean_oid,
                mode="clear",
            )
            members_map.pop(clean_oid, None)
            note = "已清除该成员的群内运行时覆盖，恢复默认继承"
        elif normalized_role == "admin":
            self._update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=clean_oid,
                mode="remove",
            )
            self._update_delta_lists(
                updated,
                add_key="admins_add",
                remove_key="admins_remove",
                item=clean_oid,
                mode="add",
            )
            members_map.pop(clean_oid, None)
            note = f"已将{target_subject}设为 {format_role_name('admin')}"
        elif normalized_role is not None:
            self._update_delta_lists(
                updated,
                add_key="blocked_add",
                remove_key="blocked_remove",
                item=clean_oid,
                mode="remove",
            )
            self._update_delta_lists(
                updated,
                add_key="admins_add",
                remove_key="admins_remove",
                item=clean_oid,
                mode="remove",
            )
            entry: dict[str, Any] = {"role": normalized_role}
            if clean_name and not clean_name.startswith("ou_"):
                entry["display_name"] = clean_name
            members_map[clean_oid] = entry
            note = f"已将{target_subject}设为 {format_role_name(normalized_role)}"
        else:
            return (
                False,
                f"无效的角色或操作 `{raw_preset}`，可选：管理员 (admin) / 信任成员 (trusted_member) / 普通成员 (member) / 只读成员 (readonly) / block / unblock / reset。",
            )

        if members_map:
            updated["members"] = members_map
        else:
            updated.pop("members", None)

        self.store.set_group_policy_override(feishu_chat_id, updated)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_role_update",
            target=clean_oid,
            status="ok",
            detail={"preset": normalized_role or preset},
        )
        return True, note

    def apply_member_capability_toggle(
        self,
        feishu_chat_id: str,
        target_open_id: str,
        raw_capability: str,
        *,
        actor_open_id: str,
        value: bool | None = None,
        display_name: str = "",
    ) -> tuple[bool, str]:
        clean_oid = (target_open_id or "").strip()
        cap_field = CAPABILITY_ALIASES.get((raw_capability or "").strip().lower())
        if not clean_oid:
            return False, "无效的目标成员 open_id。"
        if cap_field is None:
            return (
                False,
                f"未知能力 `{raw_capability}`，可选：files / cmd / docs / docs_write / local_conv / goals / swarm / admin_cmd / chat。",
            )
        if self.settings.is_global_admin(clean_oid):
            return False, "无法修改全局超级管理员（config.yaml allowed_open_ids）的权限。"

        policy, rt_override = self._effective_group_policy(feishu_chat_id)
        if clean_oid in policy.blocked_open_ids:
            return False, "该成员当前处于封禁状态，请先解除封禁再调整单项权限。"

        current_perms = self.settings.resolve_member_permissions(
            clean_oid,
            chat_id=feishu_chat_id,
            chat_type="group",
            runtime_group_override=rt_override,
        )
        cur_val = bool(current_perms is not None and getattr(current_perms, cap_field, False))
        new_val = (not cur_val) if value is None else bool(value)

        if clean_oid == actor_open_id and cap_field in ("can_admin_commands", "can_chat") and not new_val:
            return False, "为防止误锁管理权限，不支持关闭自己的管理或基础对话权限。"

        updated = dict(rt_override)
        members_map: dict[str, Any] = dict(updated.get("members") or {})
        existing_entry = members_map.get(clean_oid)
        entry: dict[str, Any] = dict(existing_entry) if isinstance(existing_entry, dict) else {}

        # If target was listed in `policy.admins` and we are turning a capability OFF,
        # move them out of `policy.admins` and materialize role="admin" in `members` so
        # `policy.admins` short-circuit does not ignore the explicit override.
        if clean_oid in policy.admins and not new_val:
            self._update_delta_lists(
                updated,
                add_key="admins_add",
                remove_key="admins_remove",
                item=clean_oid,
                mode="remove",
            )
            entry.setdefault("role", "admin")

        clean_name = (display_name or "").strip()
        if clean_name and not clean_name.startswith("ou_"):
            entry.setdefault("display_name", clean_name)
            self.store.set_cached_user_name(clean_oid, clean_name)

        entry[cap_field] = new_val
        members_map[clean_oid] = entry
        updated["members"] = members_map

        self.store.set_group_policy_override(feishu_chat_id, updated)
        short_lbl = CAPABILITY_SHORT_LABELS.get(cap_field, cap_field)
        self.store.append_audit_log(
            actor_open_id=actor_open_id or "unknown",
            chat_id=feishu_chat_id,
            action="rbac_capability_update",
            target=clean_oid,
            status="ok",
            detail={"capability": cap_field, "value": new_val},
        )
        return True, f"权限 `{short_lbl}` 已{'开启 ✅' if new_val else '关闭 ⬜'}"

    _GROUP_SUBCOMMANDS: frozenset[str] = frozenset(
        {
            "status",
            "show",
            "info",
            "list",
            "ls",
            "open",
            "context",
            "scope",
            "file-scope",
            "filescope",
            "session-scope",
            "session_scope",
            "mention",
            "default",
            "ws",
            "workspace",
            "paths",
            "path",
            "admin-scope",
            "admin_scope",
            "member-files",
            "member_files",
            "reset",
        }
    )

    def _handle_group_command(
        self,
        *,
        session_key: str,
        feishu_chat_id: str,
        sender_open_id: str,
        args: list[str],
        is_group: bool,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
    ) -> CommandResponse:
        menu_ctx = {
            "session_key": session_key,
            "feishu_chat_id": feishu_chat_id,
            "reply_to_message_id": reply_to_message_id,
            "reply_in_thread": reply_in_thread,
            "requester_open_id": sender_open_id,
            "from_menu": False,
            "from_p2p": not is_group,
        }

        target_chat_id = feishu_chat_id
        effective_args = list(args)

        if not is_group:
            if not args or args[0].strip().lower() in ("list", "ls"):
                return CommandResponse(
                    card=self.build_managed_groups_card_sync(
                        actor_open_id=sender_open_id,
                        menu_ctx=menu_ctx,
                    )
                )
            # Parse `/group <chat_id_or_name> [subcommand ...]` (supports multi-word group names)
            split_idx: int | None = None
            for idx in range(1, len(args)):
                if args[idx].strip().lower() in self._GROUP_SUBCOMMANDS:
                    split_idx = idx
                    break
            if split_idx is not None:
                group_query = " ".join(args[:split_idx]).strip()
                effective_args = args[split_idx:]
            else:
                group_query = " ".join(args).strip()
                effective_args = []

            resolved_cid, ambiguous, all_groups = self.resolve_group_target_sync(
                group_query,
                actor_open_id=sender_open_id,
            )
            if ambiguous:
                cand_lines = [
                    f"- **{c['name'] or c['chat_id']}** (`{c['chat_id']}`) · {format_file_scope_badge(c['file_scope'])}"
                    for c in ambiguous[:10]
                ]
                return CommandResponse(
                    card=build_info_card(
                        "🔍 匹配到多个群组",
                        f"关键词 `{group_query}` 匹配到多个群，请改用精确 `chat_id`：\n\n"
                        + "\n".join(cand_lines),
                        template="orange",
                    )
                )
            if resolved_cid is None:
                known_lines = [
                    f"- **{g['name'] or g['chat_id']}** (`{g['chat_id']}`)"
                    for g in all_groups[:10]
                ]
                hint = ("\n\n当前已知群组：\n" + "\n".join(known_lines)) if known_lines else ""
                return CommandResponse(
                    card=build_error_card(
                        "未找到目标群组",
                        f"未找到名为 `{group_query}` 的群组。发送 `/group` 查看全部群列表，或直接指定 `oc_...` chat_id。{hint}",
                    )
                )

            # Verify admin privilege on target group (strictly fail-closed)
            rt_check = self.store.get_group_policy_override(resolved_cid)
            target_perms = self.settings.resolve_member_permissions(
                sender_open_id,
                chat_id=resolved_cid,
                chat_type="group",
                runtime_group_override=rt_check,
            )
            if target_perms is None or not target_perms.can_admin_commands:
                return CommandResponse(
                    card=build_error_card("权限不足", f"您不是群 `{resolved_cid}` 的管理员，无法修改该群配置。")
                )
            target_chat_id = resolved_cid

        if not effective_args or effective_args[0].strip().lower() in ("status", "show", "info"):
            return CommandResponse(
                card=self.build_group_policy_card_sync(target_chat_id, menu_ctx=menu_ctx)
            )

        sub = effective_args[0].strip().lower()
        rest = effective_args[1:]
        _, rt_override = self._effective_group_policy(target_chat_id)
        updated = dict(rt_override)
        note = ""

        if sub in ("list", "ls"):
            return CommandResponse(
                card=self.build_managed_groups_card_sync(
                    actor_open_id=sender_open_id,
                    menu_ctx=menu_ctx,
                )
            )
        elif sub == "open":
            if not rest or rest[0].strip().lower() not in ("on", "off", "true", "false"):
                return CommandResponse(
                    card=build_error_card("用法错误", "用法：`/group open on` 或 `/group open off`")
                )
            val = rest[0].strip().lower() in ("on", "true")
            updated["allow_all_members"] = val
            self.store.set_group_policy_override(target_chat_id, updated)
            note = f"全员可 @ 已{'开启' if val else '关闭'}"
        elif sub == "context":
            if not rest or rest[0].strip().lower() not in ("on", "off", "true", "false"):
                return CommandResponse(
                    card=build_error_card("用法错误", "用法：`/group context on` 或 `/group context off`")
                )
            val = rest[0].strip().lower() in ("on", "true")
            updated["context_enabled"] = val
            self.store.set_group_policy_override(target_chat_id, updated)
            note = f"群上下文记忆已{'开启' if val else '关闭'}"
        elif sub == "scope":
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "用法错误",
                        "用法：`/group scope <none|workspace_ro|workspace_rw|unrestricted|inherit>` 或 `/group scope <hybrid|chat|thread>`（亦支持 `混合`/`主对话+子话题`）",
                    )
                )
            val_low = rest[0].strip().lower()
            if val_low in SESSION_SCOPE_COMMAND_ALIASES:
                ok, msg_note = self.apply_group_session_scope(
                    target_chat_id,
                    val_low,
                    actor_open_id=sender_open_id,
                )
                if not ok:
                    return CommandResponse(card=build_error_card("设置会话范围失败", msg_note))
                note = msg_note
            else:
                ok, msg_note = self.apply_group_file_scope(
                    target_chat_id,
                    val_low,
                    actor_open_id=sender_open_id,
                )
                if not ok:
                    return CommandResponse(card=build_error_card("设置文件范围失败", msg_note))
                note = msg_note
        elif sub in ("file-scope", "filescope"):
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "用法错误",
                        "用法：`/group scope <none|workspace_ro|workspace_rw|unrestricted|inherit>`",
                    )
                )
            ok, msg_note = self.apply_group_file_scope(
                target_chat_id,
                rest[0],
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置文件范围失败", msg_note))
            note = msg_note
        elif sub in ("session-scope", "session_scope"):
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "用法错误",
                        "用法：`/group session-scope <hybrid|chat|thread|inherit>`（亦支持中文 `混合`/`主对话+子话题`）",
                    )
                )
            ok, msg_note = self.apply_group_session_scope(
                target_chat_id,
                rest[0],
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置会话范围失败", msg_note))
            note = msg_note
        elif sub == "mention":
            if not rest or rest[0].strip().lower() not in ("on", "off", "default", "reset"):
                return CommandResponse(
                    card=build_error_card("用法错误", "用法：`/group mention on|off|default`")
                )
            raw_m = rest[0].strip().lower()
            if raw_m in ("default", "reset"):
                updated.pop("require_mention", None)
                note = "必须 @机器人 已恢复继承全局默认"
            else:
                updated["require_mention"] = raw_m == "on"
                note = f"必须 @机器人 已{'开启' if raw_m == 'on' else '关闭'}"
            self.store.set_group_policy_override(target_chat_id, updated)
        elif sub == "default":
            if not rest:
                return CommandResponse(
                    card=build_error_card(
                        "缺少角色参数",
                        "用法：`/group default <管理员|信任成员|普通成员|只读成员>`（亦支持英文 `admin|trusted_member|member|readonly`）",
                    )
                )
            ok, msg_note = self.apply_group_default_role(
                target_chat_id,
                rest[0],
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置默认角色失败", msg_note))
            note = msg_note
        elif sub in ("ws", "workspace"):
            if not rest:
                return CommandResponse(
                    card=build_error_card("缺少工作区名", "用法：`/group ws <工作区名|clear>`")
                )
            ok, msg_note = self.apply_group_workspace(
                target_chat_id,
                rest[0],
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置群工作区失败", msg_note))
            note = msg_note
        elif sub in ("paths", "path"):
            if not rest:
                return CommandResponse(
                    card=build_error_card("缺少路径参数", "用法：`/group paths <目录1> [目录2...]` 或 `/group paths clear`")
                )
            ok, msg_note = self.apply_group_allowed_paths(
                target_chat_id,
                rest,
                actor_open_id=sender_open_id,
                require_existing=True,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置允许路径失败", msg_note))
            note = msg_note
        elif sub in ("admin-scope", "admin_scope"):
            if not rest or rest[0].strip().lower() not in ("on", "off", "true", "false"):
                return CommandResponse(
                    card=build_error_card("用法错误", "用法：`/group admin-scope on` 或 `/group admin-scope off`")
                )
            val = rest[0].strip().lower() in ("on", "true")
            ok, msg_note = self.apply_group_admin_scope(
                target_chat_id,
                val,
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置管理员限制失败", msg_note))
            note = msg_note
        elif sub in ("member-files", "member_files"):
            if not rest or rest[0].strip().lower() not in ("on", "off", "true", "false"):
                return CommandResponse(
                    card=build_error_card("用法错误", "用法：`/group member-files on` 或 `/group member-files off`")
                )
            val = rest[0].strip().lower() in ("on", "true")
            ok, msg_note = self.apply_group_member_files(
                target_chat_id,
                val,
                actor_open_id=sender_open_id,
            )
            if not ok:
                return CommandResponse(card=build_error_card("设置默认成员可读权限失败", msg_note))
            note = msg_note
        elif sub == "reset":
            self.store.set_group_policy_override(target_chat_id, {})
            note = "已清除本群全部运行时策略覆盖，恢复 `config.yaml` 默认配置"
        else:
            return CommandResponse(
                card=build_error_card(
                    "未知的 /group 子命令",
                    (
                        "可用子命令（群内直接用，或在私聊 `/group <群名或ID> ...`）：\n"
                        "- `/group` — 打开交互式群策略配置（私聊打开跨群总览）\n"
                        "- `/group scope <none|workspace_ro|workspace_rw|unrestricted|inherit>` — 设置文件访问范围\n"
                        "- `/group ws <工作区名|clear>` — 绑定/清除群工作区\n"
                        "- `/group paths <目录1> [目录2...]` / `clear` — 设置/清除自定义允许路径\n"
                        "- `/group admin-scope on|off` — 开关群内管理员同受限\n"
                        "- `/group member-files on|off` — 开关默认成员可读工作区\n"
                        "- `/group open on|off` — 开关全员可 @\n"
                        "- `/group context on|off` — 开关群上下文记忆\n"
                        "- `/group scope hybrid|chat|thread` — 切换主对话+子话题 / 仅主对话 / 全话题隔离（亦支持 `混合`/`主对话+子话题`）\n"
                        "- `/group default <管理员|信任成员|普通成员|只读成员>` — 设置新成员默认角色（亦支持英文角色名）\n"
                        "- `/group mention on|off|default` — 开关是否必须 @机器人\n"
                        "- `/group reset` — 清除本群运行时覆盖"
                    ),
                )
            )

        self.store.append_audit_log(
            actor_open_id=sender_open_id or "unknown",
            chat_id=target_chat_id,
            action="rbac_group_command",
            target=sub,
            status="ok",
            detail={"args": effective_args, "note": note, "from_p2p": not is_group},
        )
        return CommandResponse(
            card=self.build_group_policy_card_sync(
                target_chat_id,
                status_note=f"✅ {note}",
                menu_ctx=menu_ctx,
            )
        )

    def _resolve_role_target(
        self,
        raw_target: str,
        *,
        mentions: list[dict[str, Any]],
        bot_open_id: str,
        bot_name: str,
        feishu_chat_id: str,
    ) -> tuple[str, str] | None:
        clean = (raw_target or "").strip()
        if not clean:
            return None
        if clean.startswith("ou_") and len(clean) >= 6:
            return clean, self._resolve_member_name_sync(feishu_chat_id, clean)

        clean_bot_oid = (bot_open_id or "").strip()
        clean_bot_name = (bot_name or "").strip().lower()
        non_bot_mentions: list[tuple[str, str, str]] = []
        for m in mentions:
            key = str(m.get("key") or "").strip()
            name = str(m.get("name") or "").strip()
            oid = str(m.get("open_id") or "").strip()
            if not oid and isinstance(m.get("id"), dict):
                oid = str(m["id"].get("open_id") or "").strip()
            if clean_bot_oid and oid == clean_bot_oid:
                continue
            if not clean_bot_oid and clean_bot_name and name.lower() == clean_bot_name:
                continue
            if oid:
                non_bot_mentions.append((key, name, oid))

        stripped_at = clean.lstrip("@").strip()
        for key, name, oid in non_bot_mentions:
            if clean == key or (name and stripped_at.lower() == name.lower()):
                return oid, name or mask_open_id(oid)

        if clean.startswith("@") and len(non_bot_mentions) == 1:
            _, name, oid = non_bot_mentions[0]
            return oid, name or mask_open_id(oid)

        # Fallback: match against recent group speakers or configured member names
        for sp in self.store.list_recent_group_speakers(feishu_chat_id, limit=30):
            sp_name = str(sp.get("display_name") or "").strip()
            sp_oid = str(sp.get("open_id") or "").strip()
            if sp_oid and sp_name and sp_name.lower() == stripped_at.lower():
                return sp_oid, sp_name

        policy, _ = self._effective_group_policy(feishu_chat_id)
        for oid, mcfg in policy.members.items():
            if mcfg.display_name.strip().lower() == stripped_at.lower():
                return oid, mcfg.display_name.strip()
        for oid, mcfg in self.settings.feishu.members.items():
            if mcfg.display_name.strip().lower() == stripped_at.lower():
                return oid, mcfg.display_name.strip()
        return None

    def _handle_role_command(
        self,
        *,
        session_key: str,
        feishu_chat_id: str,
        sender_open_id: str,
        args: list[str],
        is_group: bool,
        mentions: list[dict[str, Any]],
        bot_open_id: str,
        bot_name: str,
        reply_to_message_id: str | None,
        reply_in_thread: bool,
    ) -> CommandResponse:
        if not is_group:
            return CommandResponse(
                card=build_info_card(
                    "🛡️ 群成员权限管理 (/role)",
                    "请在目标**飞书群聊**内发送 `/role`（或 `/members`）查看与配置该群成员的角色与能力权限。",
                    template="blue",
                )
            )

        menu_ctx = {
            "session_key": session_key,
            "feishu_chat_id": feishu_chat_id,
            "reply_to_message_id": reply_to_message_id,
            "reply_in_thread": reply_in_thread,
            "requester_open_id": sender_open_id,
            "from_menu": False,
        }
        if not args or args[0].strip().lower() in ("list", "ls", "show"):
            return CommandResponse(
                card=self.build_group_members_card_sync(feishu_chat_id, menu_ctx=menu_ctx)
            )

        resolved = self._resolve_role_target(
            args[0],
            mentions=mentions,
            bot_open_id=bot_open_id,
            bot_name=bot_name,
            feishu_chat_id=feishu_chat_id,
        )
        if resolved is None:
            return CommandResponse(
                card=build_error_card(
                    "未识别目标成员",
                    (
                        f"无法解析目标 `{args[0]}`。\n\n"
                        "请使用 `@成员` 或完整 `ou_...` open_id，例如：\n"
                        "- `/role` — 打开成员列表卡片直接点击配置\n"
                        "- `/role @张三 信任成员`（支持：管理员/信任成员/普通成员/只读成员 或英文角色名）\n"
                        "- `/role @张三 +docs -cmd`"
                    ),
                )
            )

        target_oid, target_name = resolved
        ops = args[1:]
        if not ops:
            return CommandResponse(
                card=self.build_member_role_card_sync(
                    feishu_chat_id,
                    target_oid,
                    display_name=target_name,
                    menu_ctx=menu_ctx,
                )
            )

        notes: list[str] = []
        for tok in ops:
            clean_tok = tok.strip()
            if not clean_tok:
                continue
            if clean_tok[0] in ("+", "-") and len(clean_tok) > 1:
                enable = clean_tok[0] == "+"
                cap_name = clean_tok[1:]
                ok, msg_note = self.apply_member_capability_toggle(
                    feishu_chat_id,
                    target_oid,
                    cap_name,
                    actor_open_id=sender_open_id,
                    value=enable,
                    display_name=target_name,
                )
                if not ok:
                    return CommandResponse(card=build_error_card("权限修改失败", msg_note))
                notes.append(msg_note)
            else:
                ok, msg_note = self.apply_member_preset(
                    feishu_chat_id,
                    target_oid,
                    clean_tok,
                    actor_open_id=sender_open_id,
                    display_name=target_name,
                )
                if not ok:
                    return CommandResponse(card=build_error_card("角色修改失败", msg_note))
                notes.append(msg_note)

        return CommandResponse(
            card=self.build_member_role_card_sync(
                feishu_chat_id,
                target_oid,
                display_name=target_name,
                status_note="✅ " + "；".join(notes),
                menu_ctx=menu_ctx,
            )
        )
