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
from feishu_agent.config import Settings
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
    build_help_card,
    build_info_card,
    build_models_card,
    build_queue_list_card,
    build_status_card,
    build_swarm_board_card,
    build_swarm_list_card,
    build_swarm_posts_card,
    build_usage_card,
)
from feishu_agent.goals import (
    DEFAULT_GOAL_INTERVAL_SECONDS,
    format_duration_cn,
    parse_duration_seconds,
    parse_schedule_run_at,
    resolve_goal_model_alias,
)
from feishu_agent.models import ChatSession, GoalTask, PendingApproval
from feishu_agent.storage.store import StateStore, iso_utc, utc_now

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
        "/topic",
        "/fork",
        "/rename",
        "/rn",
        "/ws",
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
    ) -> None:
        self.settings = settings
        self.store = store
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
        )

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
    ) -> CommandResponse | None:
        """Execute a recognized slash command and return its card/text response."""
        parsed = self.parse_command(text)
        if parsed is None:
            return None
        raw_cmd, args = parsed
        cmd = self.canonical_command(raw_cmd)

        if cmd == "/menu":
            queue_count = len(list_queue(chat_id)) if list_queue is not None else 0
            menu_card = await asyncio.to_thread(
                self.build_menu_card_sync,
                chat_id=chat_id,
                sender_open_id=sender_open_id,
                session=session,
                active_running=active_running,
                feishu_chat_id=feishu_chat_id,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
                queue_count=queue_count,
            )
            return CommandResponse(card=menu_card)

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
