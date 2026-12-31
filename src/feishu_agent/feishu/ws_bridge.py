"""Feishu Open Platform WebSocket (Long Connection) bridge and event/callback parsers."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

import lark_oapi as lark
from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)

from feishu_agent.config import Settings
from feishu_agent.models import CardActionEvent, ChatType, IncomingMessage

logger = logging.getLogger(__name__)

_MENTION_PLACEHOLDER_RE = re.compile(r"@_user_\d+")


def _extract_post_text(post_obj: dict[str, Any]) -> str:
    """Extract readable plain text from Feishu `post` rich-text JSON payload."""
    body: dict[str, Any]
    if "content" in post_obj and isinstance(post_obj["content"], list):
        body = post_obj
    else:
        body = {}
        for locale_key in ("zh_cn", "en_us", "ja_jp"):
            candidate = post_obj.get(locale_key)
            if isinstance(candidate, dict):
                body = candidate
                break
        if not body:
            for value in post_obj.values():
                if isinstance(value, dict) and isinstance(value.get("content"), list):
                    body = value
                    break

    lines: list[str] = []
    title = str(body.get("title") or "").strip()
    if title:
        lines.append(title)

    paragraphs = body.get("content") or []
    if isinstance(paragraphs, list):
        for para in paragraphs:
            if not isinstance(para, list):
                continue
            parts: list[str] = []
            for elem in para:
                if not isinstance(elem, dict):
                    continue
                tag = elem.get("tag", "")
                if tag == "text":
                    parts.append(str(elem.get("text") or ""))
                elif tag == "a":
                    link_text = str(elem.get("text") or "").strip()
                    href = str(elem.get("href") or "").strip()
                    if link_text and href and link_text != href:
                        parts.append(f"{link_text} ({href})")
                    else:
                        parts.append(link_text or href)
                elif tag == "at":
                    user_name = str(elem.get("user_name") or "").strip()
                    user_id = str(elem.get("user_id") or "").strip()
                    if user_name:
                        parts.append(f"@{user_name}")
                    elif user_id:
                        parts.append(f"@{user_id}")
                elif tag == "img":
                    parts.append("[图片]")
                elif tag == "code_block":
                    code_text = str(elem.get("text") or "")
                    lang = str(elem.get("language") or "")
                    if code_text:
                        parts.append(f"\n```{lang}\n{code_text}\n```\n")
                elif tag == "md":
                    parts.append(str(elem.get("text") or ""))
            line = "".join(parts).strip()
            if line:
                lines.append(line)

    return "\n".join(lines).strip()


def _normalize_mention(mention: Any) -> dict[str, Any]:
    if isinstance(mention, dict):
        return dict(mention)
    id_obj = getattr(mention, "id", None)
    return {
        "key": getattr(mention, "key", None) or "",
        "name": getattr(mention, "name", None) or "",
        "open_id": getattr(id_obj, "open_id", None) if id_obj is not None else None,
        "user_id": getattr(id_obj, "user_id", None) if id_obj is not None else None,
        "union_id": getattr(id_obj, "union_id", None) if id_obj is not None else None,
        "tenant_key": getattr(mention, "tenant_key", None),
    }


def _non_empty(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def parse_im_message_event(data: Any) -> IncomingMessage:
    """Normalize a lark-oapi `P2ImMessageReceiveV1` event into `IncomingMessage`."""
    header = getattr(data, "header", None)
    event = getattr(data, "event", None)
    sender = getattr(event, "sender", None)
    sender_id = getattr(sender, "sender_id", None)
    message = getattr(event, "message", None)

    message_id = str(getattr(message, "message_id", None) or "")
    event_id = str(getattr(header, "event_id", None) or (f"evt_{message_id}" if message_id else ""))
    chat_id = str(getattr(message, "chat_id", None) or "")
    raw_chat_type = str(getattr(message, "chat_type", None) or "p2p").strip().lower()
    chat_type: ChatType = "p2p" if raw_chat_type == "p2p" else "group"
    sender_open_id = str(getattr(sender_id, "open_id", None) or "")
    sender_type = str(getattr(sender, "sender_type", None) or "user").strip().lower()
    msg_type = str(
        getattr(message, "message_type", None)
        or getattr(message, "msg_type", None)
        or "text"
    )

    raw_content_str = getattr(message, "content", None) or ""
    if isinstance(raw_content_str, dict):
        raw_content: dict[str, Any] = dict(raw_content_str)
    elif isinstance(raw_content_str, str) and raw_content_str.strip():
        try:
            decoded = json.loads(raw_content_str)
            raw_content = decoded if isinstance(decoded, dict) else {"value": decoded}
        except json.JSONDecodeError:
            raw_content = {"raw": raw_content_str}
    else:
        raw_content = {}

    if msg_type == "text":
        text = str(raw_content.get("text") or "")
    elif msg_type == "post":
        text = _extract_post_text(raw_content)
    elif msg_type in ("image", "file", "audio", "media", "sticker"):
        text = str(raw_content.get("text") or "")
    else:
        text = str(raw_content.get("text") or "")

    raw_mentions = getattr(message, "mentions", None) or []
    mentions = [_normalize_mention(m) for m in raw_mentions]

    created_at_ms: int | None = None
    raw_create_time = getattr(message, "create_time", None)
    if raw_create_time is not None:
        try:
            parsed_ts = int(str(raw_create_time).strip())
            if 0 < parsed_ts < 100_000_000_000:
                parsed_ts *= 1000
            if parsed_ts > 0:
                created_at_ms = parsed_ts
        except (TypeError, ValueError):
            created_at_ms = None

    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,
        sender_open_id=sender_open_id,
        sender_type=sender_type,
        msg_type=msg_type,
        text=text,
        raw_content=raw_content,
        mentions=mentions,
        root_id=_non_empty(getattr(message, "root_id", None)),
        parent_id=_non_empty(getattr(message, "parent_id", None)),
        thread_id=_non_empty(getattr(message, "thread_id", None)),
        created_at_ms=created_at_ms,
    )


def parse_card_action_event(data: Any) -> CardActionEvent:
    """Normalize a lark-oapi `P2CardActionTrigger` callback into `CardActionEvent`."""
    header = getattr(data, "header", None)
    event = getattr(data, "event", None)
    operator = getattr(event, "operator", None)
    context = getattr(event, "context", None)
    action = getattr(event, "action", None)

    event_id = _non_empty(getattr(header, "event_id", None))
    operator_open_id = str(getattr(operator, "open_id", None) or "")
    open_message_id = str(
        getattr(context, "open_message_id", None)
        or getattr(event, "open_message_id", None)
        or ""
    )
    chat_id = _non_empty(
        getattr(context, "open_chat_id", None)
        or getattr(event, "open_chat_id", None)
        or getattr(event, "chat_id", None)
    )

    raw_val = getattr(action, "value", None)
    if isinstance(raw_val, dict):
        action_value = dict(raw_val)
    elif isinstance(raw_val, str) and raw_val.strip():
        try:
            decoded = json.loads(raw_val)
            action_value = decoded if isinstance(decoded, dict) else {"value": decoded}
        except json.JSONDecodeError:
            action_value = {"value": raw_val}
    else:
        action_value = {}

    option = _non_empty(getattr(action, "option", None))

    return CardActionEvent(
        event_id=event_id,
        operator_open_id=operator_open_id,
        open_message_id=open_message_id,
        chat_id=chat_id,
        action_value=action_value,
        option=option,
    )


def _mention_open_id(mention: dict[str, Any]) -> str:
    direct = str(mention.get("open_id") or "").strip()
    if direct:
        return direct
    raw_id = mention.get("id")
    if isinstance(raw_id, dict):
        return str(raw_id.get("open_id") or "").strip()
    if isinstance(raw_id, str):
        id_type = str(mention.get("id_type") or "open_id").strip().lower()
        if id_type in ("", "open_id"):
            return raw_id.strip()
    return ""


def _is_matching_bot_mention(
    mention: dict[str, Any],
    *,
    clean_bot_open_id: str,
    clean_bot_name: str,
) -> bool:
    if clean_bot_open_id:
        return _mention_open_id(mention) == clean_bot_open_id
    if clean_bot_name:
        return str(mention.get("name") or "").strip().lower() == clean_bot_name
    return False


def _replace_mention_keys(text: str, key_map: dict[str, str]) -> str:
    if not key_map or not text:
        return text
    ordered_keys = sorted(key_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in ordered_keys))
    return pattern.sub(lambda match: key_map[match.group(0)], text)


def is_bot_mentioned(
    mentions: list[dict[str, Any]],
    *,
    bot_open_id: str = "",
    bot_name: str = "",
) -> bool:
    """Return True only when the bot itself is mentioned in `mentions`.

    Matches by `open_id` when `bot_open_id` is known, else by case-insensitive `bot_name`
    when `bot_name` is known, else falls back to `bool(mentions)`.
    """
    if not mentions:
        return False
    clean_open_id = (bot_open_id or "").strip()
    clean_name = (bot_name or "").strip().lower()
    if clean_open_id:
        return any(_mention_open_id(m) == clean_open_id for m in mentions)
    if clean_name:
        return any(str(m.get("name") or "").strip().lower() == clean_name for m in mentions)
    return True


def render_mentions_as_names(text: str, mentions: list[dict[str, Any]]) -> str:
    """Replace Feishu `@_user_N` mention keys with readable `@<name>` tokens for context storage."""
    if not text:
        return ""
    key_map: dict[str, str] = {}
    for mention in mentions:
        key = str(mention.get("key") or "").strip()
        if not key:
            continue
        name = str(mention.get("name") or "").strip()
        if name:
            key_map[key] = f"@{name}"
        else:
            open_id = _mention_open_id(mention)
            key_map[key] = f"@{open_id}" if open_id else ""
    return _replace_mention_keys(text, key_map).strip()


def strip_bot_mentions(
    text: str,
    mentions: list[dict[str, Any]],
    *,
    bot_open_id: str = "",
    bot_name: str = "",
) -> str:
    """Remove bot mention placeholders while preserving line structure.

    When `bot_open_id` (or `bot_name`) is provided, strips ONLY the bot's mention token
    (`key` / `@name`) and replaces other users' `@_user_N` keys with `@<name>` so human
    teammate mentions stay readable. When both are empty, preserves legacy behavior of
    stripping all mentions.
    """
    clean_bot_open_id = (bot_open_id or "").strip()
    clean_bot_name = (bot_name or "").strip().lower()
    targeted = bool(clean_bot_open_id or clean_bot_name)

    cleaned = text
    key_map: dict[str, str] = {}
    sentinels: dict[str, str] = {}
    names_to_strip: set[str] = set()
    protected_names: set[str] = set()

    if targeted:
        for idx, mention in enumerate(mentions):
            key = str(mention.get("key") or "").strip()
            name = str(mention.get("name") or "").strip()
            if _is_matching_bot_mention(
                mention,
                clean_bot_open_id=clean_bot_open_id,
                clean_bot_name=clean_bot_name,
            ):
                if key:
                    key_map[key] = ""
                if name:
                    names_to_strip.add(name)
            else:
                if name:
                    protected_names.add(name)
                if key:
                    replacement = (
                        f"@{name}"
                        if name
                        else (f"@{oid}" if (oid := _mention_open_id(mention)) else "")
                    )
                    if replacement:
                        sentinel = f"\x00MENTION_{idx}\x00"
                        key_map[key] = sentinel
                        sentinels[sentinel] = replacement
                    else:
                        key_map[key] = ""
        if bot_name and bot_name.strip():
            names_to_strip.add(bot_name.strip())
    else:
        for mention in mentions:
            key = str(mention.get("key") or "").strip()
            if key:
                key_map[key] = ""
            name = str(mention.get("name") or "").strip()
            if name:
                names_to_strip.add(name)

    cleaned = _replace_mention_keys(cleaned, key_map)
    if names_to_strip:
        # Single-pass longest-first regex protects teammate @names even if bot_name is a prefix
        token_actions: dict[str, str] = {n: "" for n in names_to_strip}
        for pname in protected_names:
            if pname not in names_to_strip:
                token_actions[pname] = f"@{pname}"
        ordered_names = sorted(token_actions.keys(), key=len, reverse=True)
        name_pattern = re.compile(
            r"(?<![A-Za-z0-9._%+-])@(" + "|".join(re.escape(n) for n in ordered_names) + r")"
        )
        cleaned = name_pattern.sub(lambda m: token_actions[m.group(1)], cleaned)
    cleaned = _MENTION_PLACEHOLDER_RE.sub("", cleaned)
    for sentinel, replacement in sentinels.items():
        cleaned = cleaned.replace(sentinel, replacement)
    # Clean extra spaces on each line while preserving intentional multi-line formatting
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _resolve_domain(domain: str) -> str:
    return lark.LARK_DOMAIN if domain == "lark" else lark.FEISHU_DOMAIN


def _resolve_lark_log_level(level_name: str) -> lark.LogLevel:
    mapping = {
        "DEBUG": lark.LogLevel.DEBUG,
        "INFO": lark.LogLevel.INFO,
        "WARNING": lark.LogLevel.WARNING,
        "WARN": lark.LogLevel.WARNING,
        "ERROR": lark.LogLevel.ERROR,
        "CRITICAL": lark.LogLevel.CRITICAL,
    }
    return mapping.get(level_name.upper(), lark.LogLevel.INFO)


def _build_card_action_response(payload: dict[str, Any] | None) -> P2CardActionTriggerResponse:
    """Convert a plain dict response into `P2CardActionTriggerResponse`."""
    if not payload:
        return P2CardActionTriggerResponse({})

    normalized: dict[str, Any] = {}
    if "toast" in payload and isinstance(payload["toast"], dict):
        normalized["toast"] = payload["toast"]
    if "card" in payload and isinstance(payload["card"], dict):
        card_val = payload["card"]
        if "type" in card_val and "data" in card_val:
            normalized["card"] = card_val
        else:
            normalized["card"] = {"type": "raw", "data": card_val}
    return P2CardActionTriggerResponse(normalized)


class FeishuWSBridge:
    """Feishu Long Connection WebSocket listener bridging events into the async orchestrator."""

    def __init__(
        self,
        settings: Settings,
        on_message: Callable[[IncomingMessage], None],
        on_card_action: Callable[[CardActionEvent], dict[str, Any]],
    ) -> None:
        self.settings = settings
        self._on_message = on_message
        self._on_card_action = on_card_action
        self._event_handler = self._build_event_handler()

    def _build_event_handler(self) -> lark.EventDispatcherHandler:
        return (
            lark.EventDispatcherHandler.builder(
                self.settings.secrets.encrypt_key,
                self.settings.secrets.verification_token,
                _resolve_lark_log_level(self.settings.app.log_level),
            )
            .register_p2_im_message_receive_v1(self._handle_im_message)
            .register_p2_card_action_trigger(self._handle_card_action)
            .build()
        )

    def _handle_im_message(self, data: P2ImMessageReceiveV1) -> None:
        """Fast (<3s) synchronous WS event handler; delegates immediately without blocking."""
        try:
            msg = parse_im_message_event(data)
            self._on_message(msg)
        except Exception:
            logger.exception("Unhandled error while dispatching im.message.receive_v1 event")

    def _handle_card_action(self, data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
        """Synchronous card callback handler returning toast + optional updated card."""
        try:
            event = parse_card_action_event(data)
            result = self._on_card_action(event)
            return _build_card_action_response(result)
        except Exception:
            logger.exception("Unhandled error while handling card.action.trigger callback")
            return _build_card_action_response(
                {
                    "toast": {
                        "type": "error",
                        "content": "处理卡片交互失败，请稍后重试或使用 /confirm 命令。",
                    }
                }
            )

    def build_ws_client(self) -> lark.ws.Client:
        self.settings.require_feishu_secrets()
        return lark.ws.Client(
            self.settings.secrets.app_id,
            self.settings.secrets.app_secret,
            event_handler=self._event_handler,
            domain=_resolve_domain(self.settings.feishu.domain),
            log_level=_resolve_lark_log_level(self.settings.app.log_level),
        )

    def start(self) -> None:
        """Start the blocking Feishu WebSocket long-connection client."""
        ws_client = self.build_ws_client()
        logger.info(
            "Starting Feishu WebSocket Long Connection (domain=%s)",
            self.settings.feishu.domain,
        )
        ws_client.start()


def run_handshake(settings: Settings) -> None:
    """Establish a minimal WebSocket connection so Feishu Console lets you save Long Connection mode."""
    settings.require_feishu_secrets()
    print(
        "\n====================================================================\n"
        "  Feishu Long Connection 握手模式 (Handshake Mode)\n"
        "====================================================================\n"
        "正在建立飞书 WebSocket 长连接...\n\n"
        "请在看到连接成功日志后，立刻前往【飞书开放平台】完成以下操作：\n"
        "  1. 打开你的应用 -> 左侧菜单【事件与回调】\n"
        "  2. 在【事件配置】-> 订阅方式选择「使用长连接接收事件」-> 点击【保存】\n"
        "  3. 添加事件：im.message.receive_v1（接收消息 v2.0）\n"
        "  4. 在【回调配置】-> 订阅方式选择「使用长连接接收回调」-> 点击【保存】\n"
        "  5. 添加回调：card.action.trigger（卡片回传交互）\n"
        "  6. 创建应用新版本并发布生效\n\n"
        "保存完成后按 Ctrl+C 退出本命令，再运行 `feishu-agent run` 正式启动服务。\n"
        "====================================================================\n",
        flush=True,
    )

    def _noop_msg(data: P2ImMessageReceiveV1) -> None:
        logger.info("Handshake received sample message event (ignored in handshake mode).")

    def _noop_card(data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
        return P2CardActionTriggerResponse({})

    handler = (
        lark.EventDispatcherHandler.builder(
            settings.secrets.encrypt_key,
            settings.secrets.verification_token,
            _resolve_lark_log_level(settings.app.log_level),
        )
        .register_p2_im_message_receive_v1(_noop_msg)
        .register_p2_card_action_trigger(_noop_card)
        .build()
    )
    client = lark.ws.Client(
        settings.secrets.app_id,
        settings.secrets.app_secret,
        event_handler=handler,
        domain=_resolve_domain(settings.feishu.domain),
        log_level=_resolve_lark_log_level(settings.app.log_level),
    )
    try:
        client.start()
    except KeyboardInterrupt:
        print("\n已退出握手模式。现在可以运行 `feishu-agent run` 启动主服务。")
