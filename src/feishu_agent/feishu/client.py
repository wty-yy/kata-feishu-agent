"""Feishu Open Platform REST API client built on lark-oapi."""

from __future__ import annotations

import io
import json
import logging
import sys
from typing import Any, Literal
from urllib.parse import quote

import httpx
import lark_oapi as lark
from lark_oapi.api.auth.v3 import (
    InternalTenantAccessTokenRequest,
    InternalTenantAccessTokenRequestBody,
)
from lark_oapi.api.contact.v3 import GetUserRequest
from lark_oapi.api.docx.v1 import (
    BatchDeleteDocumentBlockChildrenRequest,
    BatchDeleteDocumentBlockChildrenRequestBody,
    Block,
    CreateDocumentBlockChildrenRequest,
    CreateDocumentBlockChildrenRequestBody,
    CreateDocumentBlockDescendantRequest,
    CreateDocumentBlockDescendantRequestBody,
    CreateDocumentRequest,
    CreateDocumentRequestBody,
    GetDocumentRequest,
    ListDocumentBlockRequest,
    PatchDocumentBlockRequest,
    RawContentDocumentRequest,
    ReplaceImageRequest,
    TextElement,
    UpdateBlockRequest,
    UpdateTextElementsRequest,
)
from lark_oapi.api.drive.v1 import (
    CreateFolderFileRequest,
    CreateFolderFileRequestBody,
    CreateImportTaskRequest,
    DeleteFileRequest,
    FileUploadInfo,
    GetImportTaskRequest,
    ImportTask,
    ImportTaskMountPoint,
    ListFileRequest,
    MoveFileRequest,
    MoveFileRequestBody,
    UploadAllFileRequest,
    UploadAllFileRequestBody,
    UploadAllMediaRequest,
    UploadAllMediaRequestBody,
    UploadFinishFileRequest,
    UploadFinishFileRequestBody,
    UploadPartFileRequest,
    UploadPartFileRequestBody,
    UploadPrepareFileRequest,
)
from lark_oapi.api.im.v1 import (
    CreateImageRequest,
    CreateImageRequestBody,
    CreateMessageRequest,
    CreateMessageRequestBody,
    DeleteMessageRequest,
    GetMessageResourceRequest,
    ListChatRequest,
    ListMessageRequest,
    PatchMessageRequest,
    PatchMessageRequestBody,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)
from lark_oapi.api.wiki.v2 import (
    GetNodeSpaceRequest,
    ListSpaceNodeRequest,
    ListSpaceRequest,
)

from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAPIError
from feishu_agent.feishu.oauth import FeishuUserAuthManager
from feishu_agent.feishu.ws_bridge import _extract_post_text

logger = logging.getLogger(__name__)

MAX_CHILDREN_PER_REQUEST = 50
MAX_DESCENDANTS_PER_REQUEST = 1000
DEFAULT_BLOCK_PAGE_SIZE = 500
DRIVE_UPLOAD_ALL_MAX_BYTES = 20 * 1024 * 1024  # 20 MB single-shot Drive upload limit
DEFAULT_DRIVE_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB fallback chunk size

_LARK_LOG_LEVEL_MAP: dict[str, lark.LogLevel] = {
    "DEBUG": lark.LogLevel.DEBUG,
    "INFO": lark.LogLevel.INFO,
    "WARNING": lark.LogLevel.WARNING,
    "WARN": lark.LogLevel.WARNING,
    "ERROR": lark.LogLevel.ERROR,
    "CRITICAL": lark.LogLevel.CRITICAL,
}


def _redirect_lark_logger_to_stderr() -> None:
    """Ensure lark-oapi never writes logs to stdout (which breaks stdio MCP JSON-RPC)."""
    lark_logger = logging.getLogger("Lark")
    for handler in lark_logger.handlers:
        if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
            handler.setStream(sys.stderr)


def _resolve_domain(domain: str) -> str:
    if domain == "lark":
        return lark.LARK_DOMAIN
    return lark.FEISHU_DOMAIN


def _resolve_log_level(level_name: str) -> lark.LogLevel:
    return _LARK_LOG_LEVEL_MAP.get(level_name.upper(), lark.LogLevel.WARNING)


def _model_to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    marshaled = lark.JSON.marshal(obj)
    if not marshaled:
        return {}
    data = json.loads(marshaled)
    return data if isinstance(data, dict) else {}


def _dict_to_block(block_dict: dict[str, Any]) -> Block:
    return lark.JSON.unmarshal(json.dumps(block_dict, ensure_ascii=False), Block)


def _dict_to_text_element(element_dict: dict[str, Any]) -> TextElement:
    return lark.JSON.unmarshal(json.dumps(element_dict, ensure_ascii=False), TextElement)


def _extract_interactive_card_text(card_obj: dict[str, Any]) -> str:
    """Extract concise readable text from a Feishu interactive card JSON body."""
    parts: list[str] = []
    header = card_obj.get("header")
    if isinstance(header, dict):
        title = header.get("title")
        if isinstance(title, dict):
            t_text = str(title.get("content") or title.get("text") or "").strip()
            if t_text:
                parts.append(t_text)
        elif isinstance(title, str) and title.strip():
            parts.append(title.strip())

    def _collect_elements(elems: Any) -> None:
        if not isinstance(elems, list):
            return
        for elem in elems:
            if not isinstance(elem, dict):
                continue
            tag = str(elem.get("tag") or "").strip().lower()
            if tag == "markdown":
                c = str(elem.get("content") or "").strip()
                if c:
                    parts.append(c)
            elif tag == "div":
                txt = elem.get("text")
                if isinstance(txt, dict):
                    c = str(txt.get("content") or "").strip()
                    if c:
                        parts.append(c)
            elif tag == "plain_text" or tag == "lark_md":
                c = str(elem.get("content") or "").strip()
                if c:
                    parts.append(c)
            elif tag == "note":
                _collect_elements(elem.get("elements"))
            elif tag in ("column_set", "column", "collapsible_panel"):
                _collect_elements(elem.get("columns"))
                _collect_elements(elem.get("elements"))

    body = card_obj.get("body")
    if isinstance(body, dict) and isinstance(body.get("elements"), list):
        _collect_elements(body.get("elements"))
    else:
        _collect_elements(card_obj.get("elements"))

    if not parts:
        title_str = str(card_obj.get("title") or "").strip()
        if title_str:
            parts.append(title_str)
    joined = "\n".join(parts).strip()
    return joined if joined else "[卡片消息]"


def _extract_im_message_text(msg_type: str, raw_content: Any) -> str:
    """Extract normalized readable text from a Feishu IM history message body."""
    if isinstance(raw_content, dict):
        parsed: dict[str, Any] = dict(raw_content)
    elif isinstance(raw_content, str) and raw_content.strip():
        try:
            decoded = json.loads(raw_content)
            parsed = decoded if isinstance(decoded, dict) else {"text": str(decoded)}
        except json.JSONDecodeError:
            return raw_content.strip()
    else:
        parsed = {}

    kind = (msg_type or "text").strip().lower()
    if kind == "text":
        return str(parsed.get("text") or "")
    if kind == "post":
        return _extract_post_text(parsed)
    if kind == "interactive":
        return _extract_interactive_card_text(parsed)
    if kind == "image":
        return "[图片]"
    if kind == "file":
        fname = str(parsed.get("file_name") or "").strip()
        return f"[文件: {fname}]" if fname else "[文件]"
    if kind == "audio":
        return "[语音]"
    if kind == "media":
        fname = str(parsed.get("file_name") or "").strip()
        return f"[视频: {fname}]" if fname else "[视频]"
    if kind == "sticker":
        return "[表情]"
    text = str(parsed.get("text") or "").strip()
    return text if text else f"[{kind}]"


def _normalize_history_mentions(raw_mentions: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_mentions, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_mentions:
        m = _model_to_dict(item)
        raw_id = m.get("id")
        id_type = str(m.get("id_type") or "open_id").strip().lower()
        open_id: str | None = None
        user_id: str | None = None
        union_id: str | None = None
        if isinstance(raw_id, dict):
            open_id = raw_id.get("open_id")
            user_id = raw_id.get("user_id")
            union_id = raw_id.get("union_id")
        elif isinstance(raw_id, str) and raw_id.strip():
            if id_type == "user_id":
                user_id = raw_id.strip()
            elif id_type == "union_id":
                union_id = raw_id.strip()
            else:
                open_id = raw_id.strip()
        out.append(
            {
                "key": str(m.get("key") or ""),
                "name": str(m.get("name") or ""),
                "open_id": open_id,
                "user_id": user_id,
                "union_id": union_id,
                "tenant_key": m.get("tenant_key"),
            }
        )
    return out


def _parse_feishu_timestamp_ms(value: Any) -> int:
    if value is None:
        return 0
    try:
        ts = int(str(value).strip())
    except (TypeError, ValueError):
        return 0
    if 0 < ts < 100_000_000_000:
        ts *= 1000
    return max(0, ts)


class LarkFeishuClient:
    """Concrete FeishuClientProtocol implementation wrapping lark_oapi.Client."""

    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: lark.Client | None = None,
        user_auth: FeishuUserAuthManager | None = None,
    ) -> None:
        _redirect_lark_logger_to_stderr()
        self.settings = settings
        self.user_auth = user_auth
        if sdk_client is not None:
            self._client = sdk_client
            self._user_client = sdk_client
        else:
            settings.require_feishu_secrets()
            domain = _resolve_domain(settings.feishu.domain)
            log_level = _resolve_log_level(settings.app.log_level)
            self._client = (
                lark.Client.builder()
                .app_id(settings.secrets.app_id)
                .app_secret(settings.secrets.app_secret)
                .domain(domain)
                .log_level(log_level)
                .build()
            )
            # lark-oapi ignores RequestOption.user_access_token unless enable_set_token(True),
            # while enable_set_token(True) disables automatic tenant_access_token management.
            # Keep a dedicated user-token client for Drive/Docx/Wiki and a tenant client for IM.
            self._user_client = (
                lark.Client.builder()
                .app_id(settings.secrets.app_id)
                .app_secret(settings.secrets.app_secret)
                .domain(domain)
                .log_level(log_level)
                .enable_set_token(True)
                .build()
            )
            _redirect_lark_logger_to_stderr()

    def _get_user_request_option(self) -> lark.RequestOption | None:
        if self.user_auth is None:
            return None
        token = self.user_auth.get_valid_access_token()
        if not token:
            return None
        return lark.RequestOption.builder().user_access_token(token).build()

    def _raw_user_http(
        self,
        method: str,
        path: str,
        *,
        action: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        token = self.user_auth.get_valid_access_token() if self.user_auth is not None else None
        if not token:
            raise FeishuAPIError(
                f"{action} requires User OAuth authorization. Run `feishu-agent auth-user` first."
            )
        origin = (
            "https://open.larksuite.com"
            if self.settings.feishu.domain == "lark"
            else "https://open.feishu.cn"
        )
        url = f"{origin}{path}"
        try:
            resp = httpx.request(
                method,
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json; charset=utf-8",
                },
                json=json_body,
                params=params,
                timeout=timeout,
            )
            payload = resp.json()
        except Exception as exc:
            raise FeishuAPIError(f"{action} HTTP request error: {exc}") from exc

        if not isinstance(payload, dict):
            raise FeishuAPIError(f"{action} returned unexpected payload: {payload}")
        code = payload.get("code")
        if code not in (None, 0):
            err_msg = str(payload.get("msg") or "unknown error")
            int_code = int(code)
            if "/sheets/" in path and int_code in (99991672, 99991679):
                err_msg = (
                    f"{err_msg} — Hint: enable `sheets:spreadsheet` and "
                    "`sheets:spreadsheet:readonly` in Feishu Developer Console and run "
                    "`feishu-agent auth-user`."
                )
            raise FeishuAPIError(
                f"{action} failed: {err_msg}",
                code=int_code,
                log_id=resp.headers.get("x-tt-logid"),
            )
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _check_response(resp: Any, action: str) -> None:
        if resp is None:
            raise FeishuAPIError(f"{action} returned no response")
        if not resp.success():
            code = getattr(resp, "code", None)
            msg = getattr(resp, "msg", None) or "unknown Feishu API error"
            log_id = resp.get_log_id() if hasattr(resp, "get_log_id") else None
            troubleshooter: str | None = None
            if hasattr(resp, "get_troubleshooter"):
                try:
                    troubleshooter = resp.get_troubleshooter()
                except Exception:
                    err_obj = getattr(resp, "error", None)
                    if isinstance(err_obj, dict):
                        troubleshooter = err_obj.get("troubleshooter")
            detail = f"{action} failed: {msg}"
            if troubleshooter:
                detail = f"{detail} ({troubleshooter})"
            raise FeishuAPIError(detail, code=code, log_id=log_id)

    def _active_sdk(self, prefer_user: bool) -> tuple[lark.Client, lark.RequestOption | None]:
        if prefer_user:
            option = self._get_user_request_option()
            if option is not None:
                return self._user_client, option
        return self._client, None

    def _call(
        self,
        action: str,
        fn: Any,
        request: Any,
        *,
        option: lark.RequestOption | None = None,
    ) -> Any:
        try:
            resp = fn(request, option) if option is not None else fn(request)
        except FeishuAPIError:
            raise
        except Exception as exc:
            raise FeishuAPIError(f"{action} request error: {exc}") from exc
        self._check_response(resp, action)
        return resp

    # ------------------------------------------------------------------
    # IM Messages & Resources
    # ------------------------------------------------------------------
    def _send_im_message(
        self,
        *,
        action: str,
        chat_id: str,
        msg_type: str,
        content: str,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        if reply_to_message_id:
            body_builder = ReplyMessageRequestBody.builder().msg_type(msg_type).content(content)
            if reply_in_thread:
                body_builder = body_builder.reply_in_thread(True)
            req = (
                ReplyMessageRequest.builder()
                .message_id(reply_to_message_id)
                .request_body(body_builder.build())
                .build()
            )
            resp = self._call(action, self._client.im.v1.message.reply, req)
        else:
            req = (
                CreateMessageRequest.builder()
                .receive_id_type("chat_id")
                .request_body(
                    CreateMessageRequestBody.builder()
                    .receive_id(chat_id)
                    .msg_type(msg_type)
                    .content(content)
                    .build()
                )
                .build()
            )
            resp = self._call(action, self._client.im.v1.message.create, req)

        message_id = getattr(getattr(resp, "data", None), "message_id", None)
        if not message_id:
            raise FeishuAPIError(f"{action} succeeded without returning message_id")
        return str(message_id)

    def send_text_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        content = json.dumps({"text": text}, ensure_ascii=False)
        return self._send_im_message(
            action="send_text_message",
            chat_id=chat_id,
            msg_type="text",
            content=content,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )

    def send_card_message(
        self,
        chat_id: str,
        card: dict[str, Any],
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        content = json.dumps(card, ensure_ascii=False)
        return self._send_im_message(
            action="send_card_message",
            chat_id=chat_id,
            msg_type="interactive",
            content=content,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )

    def update_card_message(self, message_id: str, card: dict[str, Any]) -> None:
        content = json.dumps(card, ensure_ascii=False)
        req = (
            PatchMessageRequest.builder()
            .message_id(message_id)
            .request_body(PatchMessageRequestBody.builder().content(content).build())
            .build()
        )
        self._call("update_card_message", self._client.im.v1.message.patch, req)

    def delete_message(self, message_id: str) -> None:
        """Recall/delete a bot-sent IM message (`DELETE /open-apis/im/v1/messages/:message_id`)."""
        clean_id = (message_id or "").strip()
        if not clean_id:
            return
        req = DeleteMessageRequest.builder().message_id(clean_id).build()
        self._call("delete_message", self._client.im.v1.message.delete, req)

    def upload_im_image(
        self,
        image_bytes: bytes,
        *,
        image_type: Literal["message", "avatar"] = "message",
    ) -> str:
        """Upload an image via Feishu IM (`im/v1/images`) and return its `image_key`."""
        if not image_bytes:
            raise FeishuAPIError("upload_im_image received empty image bytes")
        req = (
            CreateImageRequest.builder()
            .request_body(
                CreateImageRequestBody.builder()
                .image_type(image_type)
                .image(io.BytesIO(image_bytes))
                .build()
            )
            .build()
        )
        resp = self._call("upload_im_image", self._client.im.v1.image.create, req)
        image_key = getattr(getattr(resp, "data", None), "image_key", None)
        if not image_key:
            raise FeishuAPIError("upload_im_image succeeded without returning image_key")
        return str(image_key)

    def send_image_message(
        self,
        chat_id: str,
        image_key: str,
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        """Send an IM image message (`msg_type='image'`) to a chat or thread."""
        content = json.dumps({"image_key": image_key}, ensure_ascii=False)
        return self._send_im_message(
            action="send_image_message",
            chat_id=chat_id,
            msg_type="image",
            content=content,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )

    def download_message_resource(
        self,
        message_id: str,
        file_key: str,
        resource_type: Literal["image", "file"],
    ) -> bytes:
        req = (
            GetMessageResourceRequest.builder()
            .message_id(message_id)
            .file_key(file_key)
            .type(resource_type)
            .build()
        )
        resp = self._call(
            "download_message_resource",
            self._client.im.v1.message_resource.get,
            req,
        )
        file_obj = getattr(resp, "file", None)
        if file_obj is not None:
            data = file_obj.read()
            if isinstance(data, bytes):
                return data
            return bytes(data)
        raw = getattr(resp, "raw", None)
        if raw is not None and isinstance(getattr(raw, "content", None), bytes):
            return raw.content
        raise FeishuAPIError("download_message_resource returned empty file body")

    def get_bot_info(self) -> dict[str, Any]:
        """Fetch bot identity (`open_id`, `app_name`) via `GET /open-apis/bot/v3/info`.

        Returns `{}` with a warning on failure rather than raising.
        """
        try:
            req = (
                lark.BaseRequest.builder()
                .http_method(lark.HttpMethod.GET)
                .uri("/open-apis/bot/v3/info")
                .token_types({lark.AccessTokenType.TENANT})
                .build()
            )
            resp = self._client.request(req)
            if resp is None or not resp.success():
                logger.warning(
                    "get_bot_info failed (code=%s, msg=%s)",
                    getattr(resp, "code", None),
                    getattr(resp, "msg", None),
                )
                return {}
            raw = getattr(resp, "raw", None)
            raw_content = getattr(raw, "content", None)
            payload: dict[str, Any] = {}
            if isinstance(raw_content, (bytes, bytearray)):
                decoded = json.loads(raw_content.decode("utf-8"))
                if isinstance(decoded, dict):
                    payload = decoded
            elif isinstance(raw_content, str) and raw_content.strip():
                decoded = json.loads(raw_content)
                if isinstance(decoded, dict):
                    payload = decoded
            bot = payload.get("bot")
            if not isinstance(bot, dict):
                data = payload.get("data")
                bot = data.get("bot") if isinstance(data, dict) else None
            if not isinstance(bot, dict):
                return {}
            result: dict[str, Any] = {}
            open_id = str(bot.get("open_id") or "").strip()
            app_name = str(bot.get("app_name") or "").strip()
            if open_id:
                result["open_id"] = open_id
            if app_name:
                result["app_name"] = app_name
            return result
        except Exception as exc:
            logger.warning("get_bot_info failed: %s", exc)
            return {}

    def list_bot_chats(
        self,
        page_size: int = 50,
        max_pages: int = 4,
    ) -> list[dict[str, Any]]:
        """List group chats joined by the bot via `GET /open-apis/im/v1/chats`.

        Gracefully returns `[]` (or collected pages so far) with a warning on API/permission errors.
        """
        safe_page_size = max(1, min(100, int(page_size)))
        safe_max_pages = max(1, int(max_pages))
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        page_token = ""

        for _ in range(safe_max_pages):
            try:
                builder = (
                    ListChatRequest.builder()
                    .user_id_type("open_id")
                    .page_size(safe_page_size)
                )
                if page_token:
                    builder = builder.page_token(page_token)
                req = builder.build()
                resp = self._client.im.v1.chat.list(req)
                if resp is None or not resp.success():
                    logger.warning(
                        "list_bot_chats failed (code=%s, msg=%s)",
                        getattr(resp, "code", None),
                        getattr(resp, "msg", None),
                    )
                    break
                data = getattr(resp, "data", None)
                items = getattr(data, "items", None) or []
            except Exception as exc:
                logger.warning("list_bot_chats failed: %s", exc)
                break

            for raw_item in items:
                item = _model_to_dict(raw_item)
                chat_id = str(item.get("chat_id") or "").strip()
                if not chat_id or chat_id in seen_ids:
                    continue
                chat_mode = str(item.get("chat_mode") or "").strip()
                if chat_mode.lower() == "p2p":
                    continue
                seen_ids.add(chat_id)
                results.append(
                    {
                        "chat_id": chat_id,
                        "name": str(item.get("name") or "").strip(),
                        "description": str(item.get("description") or "").strip(),
                        "chat_mode": chat_mode,
                        "owner_id": str(item.get("owner_id") or "").strip(),
                    }
                )

            has_more = bool(getattr(data, "has_more", False))
            next_token = str(getattr(data, "page_token", "") or "").strip()
            if not has_more or not next_token:
                break
            page_token = next_token

        return results

    def list_chat_messages(
        self,
        container_id: str,
        *,
        container_id_type: Literal["chat", "thread"] = "chat",
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        """Fetch recent chat/thread messages via `GET /open-apis/im/v1/messages`.

        Queries newest-first (`ByCreateTimeDesc`) and returns normalized dicts sorted
        chronologically (oldest-first). Gracefully returns `[]` with a warning on failure.
        """
        clean_container = (container_id or "").strip()
        if not clean_container or page_size <= 0:
            return []
        try:
            req = (
                ListMessageRequest.builder()
                .container_id_type(container_id_type)
                .container_id(clean_container)
                .sort_type("ByCreateTimeDesc")
                .page_size(max(1, min(50, int(page_size))))
                .build()
            )
            resp = self._client.im.v1.message.list(req)
            if resp is None or not resp.success():
                logger.warning(
                    "list_chat_messages failed for %s (code=%s, msg=%s)",
                    clean_container,
                    getattr(resp, "code", None),
                    getattr(resp, "msg", None),
                )
                return []
            data = getattr(resp, "data", None)
            items = getattr(data, "items", None) or []
        except Exception as exc:
            logger.warning("list_chat_messages failed for %s: %s", clean_container, exc)
            return []

        normalized: list[dict[str, Any]] = []
        for raw_item in items:
            item = _model_to_dict(raw_item)
            if item.get("deleted"):
                continue
            message_id = str(item.get("message_id") or "").strip()
            if not message_id:
                continue
            sender = item.get("sender") if isinstance(item.get("sender"), dict) else {}
            sender_type = str(sender.get("sender_type") or "user").strip().lower()
            sender_id_type = str(sender.get("id_type") or "").strip().lower()
            if sender_type == "app":
                sender_open_id = str(sender.get("open_bot_id") or sender.get("id") or "").strip()
            elif sender_id_type in ("", "open_id"):
                sender_open_id = str(sender.get("id") or "").strip()
            else:
                sender_open_id = str(sender.get("id") or "").strip()
            sender_name = str(sender.get("sender_name") or "").strip()

            msg_type = str(item.get("msg_type") or "text").strip()
            body = item.get("body") if isinstance(item.get("body"), dict) else {}
            text = _extract_im_message_text(msg_type, body.get("content"))
            mentions = _normalize_history_mentions(item.get("mentions"))
            chat_id = str(item.get("chat_id") or "").strip()
            if not chat_id and container_id_type == "chat":
                chat_id = clean_container
            thread_id = str(item.get("thread_id") or "").strip()
            if not thread_id and container_id_type == "thread":
                thread_id = clean_container

            normalized.append(
                {
                    "message_id": message_id,
                    "chat_id": chat_id,
                    "thread_id": thread_id,
                    "root_id": str(item.get("root_id") or "").strip(),
                    "parent_id": str(item.get("parent_id") or "").strip(),
                    "sender_open_id": sender_open_id,
                    "sender_name": sender_name,
                    "sender_type": sender_type,
                    "msg_type": msg_type,
                    "text": text,
                    "created_at_ms": _parse_feishu_timestamp_ms(item.get("create_time")),
                    "mentions": mentions,
                }
            )

        # Convert ByCreateTimeDesc (newest-first) to chronological oldest-first
        normalized.reverse()
        normalized.sort(key=lambda m: int(m.get("created_at_ms") or 0))
        return normalized

    def get_user_display_name(self, open_id: str) -> str | None:
        """Resolve a user's display name via `GET /open-apis/contact/v3/users/:open_id`.

        Returns `None` cleanly on permission denied or any API error without raising.
        """
        clean_id = (open_id or "").strip()
        if not clean_id:
            return None
        try:
            req = (
                GetUserRequest.builder()
                .user_id(clean_id)
                .user_id_type("open_id")
                .build()
            )
            resp = self._client.contact.v3.user.get(req)
            if resp is None or not resp.success():
                logger.debug(
                    "get_user_display_name unavailable for %s (code=%s, msg=%s)",
                    clean_id,
                    getattr(resp, "code", None),
                    getattr(resp, "msg", None),
                )
                return None
            user = getattr(getattr(resp, "data", None), "user", None)
            if user is None:
                return None
            for attr in ("name", "nickname", "en_name"):
                val = str(getattr(user, attr, None) or "").strip()
                if val:
                    return val
            return None
        except Exception as exc:
            logger.debug("get_user_display_name failed for %s: %s", clean_id, exc)
            return None

    # ------------------------------------------------------------------
    # Wiki & Docx Read APIs
    # ------------------------------------------------------------------
    def resolve_wiki_node(self, node_token: str) -> dict[str, Any]:
        req = (
            GetNodeSpaceRequest.builder()
            .token(node_token)
            .obj_type("wiki")
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call("resolve_wiki_node", sdk.wiki.v2.space.get_node, req, option=opt)
        node = getattr(getattr(resp, "data", None), "node", None)
        if node is None:
            raise FeishuAPIError(f"resolve_wiki_node returned empty node for token '{node_token}'")
        return _model_to_dict(node)

    def get_document_meta(self, document_id: str) -> dict[str, Any]:
        req = GetDocumentRequest.builder().document_id(document_id).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call("get_document_meta", sdk.docx.v1.document.get, req, option=opt)
        document = getattr(getattr(resp, "data", None), "document", None)
        if document is None:
            raise FeishuAPIError(f"get_document_meta returned empty document for '{document_id}'")
        return _model_to_dict(document)

    def get_document_raw_content(self, document_id: str) -> str:
        req = RawContentDocumentRequest.builder().document_id(document_id).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "get_document_raw_content",
            sdk.docx.v1.document.raw_content,
            req,
            option=opt,
        )
        content = getattr(getattr(resp, "data", None), "content", None)
        return str(content) if content is not None else ""

    def list_document_blocks(self, document_id: str) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        page_token: str | None = None
        seen_tokens: set[str] = set()

        while True:
            builder = (
                ListDocumentBlockRequest.builder()
                .document_id(document_id)
                .document_revision_id(-1)
                .page_size(DEFAULT_BLOCK_PAGE_SIZE)
            )
            if page_token:
                builder = builder.page_token(page_token)
            req = builder.build()

            sdk, opt = self._active_sdk(prefer_user=True)
            resp = self._call(
                "list_document_blocks",
                sdk.docx.v1.document_block.list,
                req,
                option=opt,
            )
            data = getattr(resp, "data", None)
            items = getattr(data, "items", None) or []
            blocks.extend(_model_to_dict(item) for item in items)

            has_more = bool(getattr(data, "has_more", False))
            next_token = getattr(data, "page_token", None) or ""
            if not has_more or not next_token or next_token in seen_tokens:
                break
            seen_tokens.add(next_token)
            page_token = next_token

        return blocks

    # ------------------------------------------------------------------
    # Docx Write & Drive Media APIs
    # ------------------------------------------------------------------
    def create_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        children: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]:
        if not children:
            return []

        created_all: list[dict[str, Any]] = []
        current_index = index

        for offset in range(0, len(children), MAX_CHILDREN_PER_REQUEST):
            batch = children[offset : offset + MAX_CHILDREN_PER_REQUEST]
            block_models = [_dict_to_block(child) for child in batch]
            body = (
                CreateDocumentBlockChildrenRequestBody.builder()
                .children(block_models)
                .index(current_index)
                .build()
            )
            req = (
                CreateDocumentBlockChildrenRequest.builder()
                .document_id(document_id)
                .block_id(parent_block_id)
                .document_revision_id(-1)
                .request_body(body)
                .build()
            )
            sdk, opt = self._active_sdk(prefer_user=True)
            resp = self._call(
                "create_block_children",
                sdk.docx.v1.document_block_children.create,
                req,
                option=opt,
            )
            data = getattr(resp, "data", None)
            batch_created = [_model_to_dict(b) for b in (getattr(data, "children", None) or [])]
            created_all.extend(batch_created)
            if current_index >= 0:
                current_index += len(batch_created) if batch_created else len(batch)

        return created_all

    def create_block_descendant(
        self,
        document_id: str,
        parent_block_id: str,
        children_id: list[str],
        descendants: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]:
        if not children_id or not descendants:
            return []
        if len(descendants) > MAX_DESCENDANTS_PER_REQUEST:
            raise FeishuAPIError(
                f"create_block_descendant exceeds Feishu limit of {MAX_DESCENDANTS_PER_REQUEST} "
                f"blocks per request (got {len(descendants)})."
            )

        block_models = [_dict_to_block(blk) for blk in descendants]
        body = (
            CreateDocumentBlockDescendantRequestBody.builder()
            .children_id(list(children_id))
            .descendants(block_models)
            .index(index)
            .build()
        )
        req = (
            CreateDocumentBlockDescendantRequest.builder()
            .document_id(document_id)
            .block_id(parent_block_id)
            .document_revision_id(-1)
            .request_body(body)
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "create_block_descendant",
            sdk.docx.v1.document_block_descendant.create,
            req,
            option=opt,
        )
        data = getattr(resp, "data", None)
        all_created = [_model_to_dict(b) for b in (getattr(data, "children", None) or [])]

        id_map: dict[str, str] = {}
        for rel in getattr(data, "block_id_relations", None) or []:
            rel_dict = _model_to_dict(rel)
            temp_id = str(rel_dict.get("temporary_block_id") or "")
            real_id = str(rel_dict.get("block_id") or "")
            if temp_id and real_id:
                id_map[temp_id] = real_id

        by_id = {str(b.get("block_id")): b for b in all_created if b.get("block_id")}
        if id_map:
            top_level: list[dict[str, Any]] = []
            for temp_id in children_id:
                real_id = id_map.get(temp_id)
                if real_id and real_id in by_id:
                    top_level.append(by_id[real_id])
                elif real_id:
                    top_level.append({"block_id": real_id})
            if top_level:
                return top_level

        direct_children = [b for b in all_created if b.get("parent_id") == parent_block_id]
        if direct_children:
            return direct_children
        return all_created[: len(children_id)]

    def update_block_text(
        self,
        document_id: str,
        block_id: str,
        elements: list[dict[str, Any]],
    ) -> dict[str, Any]:
        elem_models = [_dict_to_text_element(elem) for elem in elements]
        body = (
            UpdateBlockRequest.builder()
            .update_text_elements(
                UpdateTextElementsRequest.builder().elements(elem_models).build()
            )
            .build()
        )
        req = (
            PatchDocumentBlockRequest.builder()
            .document_id(document_id)
            .block_id(block_id)
            .document_revision_id(-1)
            .request_body(body)
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "update_block_text",
            sdk.docx.v1.document_block.patch,
            req,
            option=opt,
        )
        block = getattr(getattr(resp, "data", None), "block", None)
        return _model_to_dict(block)

    def delete_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        start_index: int,
        end_index: int,
    ) -> None:
        if start_index < 0 or end_index <= start_index:
            raise FeishuAPIError(
                f"Invalid delete_block_children range: start_index={start_index}, end_index={end_index}"
            )
        body = (
            BatchDeleteDocumentBlockChildrenRequestBody.builder()
            .start_index(start_index)
            .end_index(end_index)
            .build()
        )
        req = (
            BatchDeleteDocumentBlockChildrenRequest.builder()
            .document_id(document_id)
            .block_id(parent_block_id)
            .document_revision_id(-1)
            .request_body(body)
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        self._call(
            "delete_block_children",
            sdk.docx.v1.document_block_children.batch_delete,
            req,
            option=opt,
        )

    def upload_media_for_docx_image(
        self,
        image_block_id: str,
        file_name: str,
        file_bytes: bytes,
    ) -> str:
        body = (
            UploadAllMediaRequestBody.builder()
            .file_name(file_name)
            .parent_type("docx_image")
            .parent_node(image_block_id)
            .size(len(file_bytes))
            .file(io.BytesIO(file_bytes))
            .build()
        )
        req = UploadAllMediaRequest.builder().request_body(body).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "upload_media_for_docx_image",
            sdk.drive.v1.media.upload_all,
            req,
            option=opt,
        )
        file_token = getattr(getattr(resp, "data", None), "file_token", None)
        if not file_token:
            raise FeishuAPIError("upload_media_for_docx_image did not return file_token")
        return str(file_token)

    def replace_image_block(
        self,
        document_id: str,
        image_block_id: str,
        file_token: str,
    ) -> dict[str, Any]:
        body = (
            UpdateBlockRequest.builder()
            .replace_image(ReplaceImageRequest.builder().token(file_token).build())
            .build()
        )
        req = (
            PatchDocumentBlockRequest.builder()
            .document_id(document_id)
            .block_id(image_block_id)
            .document_revision_id(-1)
            .request_body(body)
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "replace_image_block",
            sdk.docx.v1.document_block.patch,
            req,
            option=opt,
        )
        block = getattr(getattr(resp, "data", None), "block", None)
        return _model_to_dict(block)

    # ------------------------------------------------------------------
    # Cloud Drive & Wiki Space Management APIs
    # ------------------------------------------------------------------
    def get_drive_root_meta(self) -> dict[str, Any]:
        return self._raw_user_http(
            "GET",
            "/open-apis/drive/explorer/v2/root_folder/meta",
            action="get_drive_root_meta",
        )

    def list_drive_files(
        self,
        folder_token: str = "",
        *,
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        builder = ListFileRequest.builder().page_size(max(1, min(200, page_size)))
        if folder_token.strip():
            builder = builder.folder_token(folder_token.strip())
        if page_token.strip():
            builder = builder.page_token(page_token.strip())
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "list_drive_files",
            sdk.drive.v1.file.list,
            builder.build(),
            option=opt,
        )
        data = getattr(resp, "data", None)
        files = [_model_to_dict(f) for f in (getattr(data, "files", None) or [])]
        return {
            "files": files,
            "has_more": bool(getattr(data, "has_more", False)),
            "next_page_token": getattr(data, "next_page_token", None) or "",
        }

    def search_drive_docs(
        self,
        query: str,
        *,
        doc_types: list[str] | None = None,
        count: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "search_key": query.strip(),
            "count": max(1, min(50, count)),
            "offset": max(0, offset),
        }
        if doc_types:
            body["docs_types"] = list(doc_types)
        return self._raw_user_http(
            "POST",
            "/open-apis/suite/docs-api/search/object",
            action="search_drive_docs",
            json_body=body,
        )

    def create_drive_folder(self, name: str, folder_token: str) -> dict[str, Any]:
        body = (
            CreateFolderFileRequestBody.builder()
            .name(name.strip())
            .folder_token(folder_token.strip())
            .build()
        )
        req = CreateFolderFileRequest.builder().request_body(body).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "create_drive_folder",
            sdk.drive.v1.file.create_folder,
            req,
            option=opt,
        )
        return _model_to_dict(getattr(resp, "data", None))

    def upload_file_to_drive(
        self,
        folder_token: str,
        file_name: str,
        file_bytes: bytes,
    ) -> dict[str, Any]:
        """Upload a standalone file directly into a Feishu Cloud Drive folder (`explorer`).

        Uses `drive/v1/files/upload_all` for files <= 20 MB and automatically switches
        to `upload_prepare` / `upload_part` / `upload_finish` for larger files.
        """
        clean_folder = folder_token.strip()
        clean_name = file_name.strip()
        if not clean_folder:
            raise FeishuAPIError("upload_file_to_drive requires a non-empty folder_token")
        if not clean_name:
            raise FeishuAPIError("upload_file_to_drive requires a non-empty file_name")
        if not file_bytes:
            raise FeishuAPIError("upload_file_to_drive received empty file bytes")

        total_size = len(file_bytes)
        if total_size <= DRIVE_UPLOAD_ALL_MAX_BYTES:
            body = (
                UploadAllFileRequestBody.builder()
                .file_name(clean_name)
                .parent_type("explorer")
                .parent_node(clean_folder)
                .size(total_size)
                .file(io.BytesIO(file_bytes))
                .build()
            )
            req = UploadAllFileRequest.builder().request_body(body).build()
            sdk, opt = self._active_sdk(prefer_user=True)
            resp = self._call(
                "upload_file_to_drive",
                sdk.drive.v1.file.upload_all,
                req,
                option=opt,
            )
            data = _model_to_dict(getattr(resp, "data", None))
        else:
            prep_body = (
                FileUploadInfo.builder()
                .file_name(clean_name)
                .parent_type("explorer")
                .parent_node(clean_folder)
                .size(total_size)
                .build()
            )
            prep_req = UploadPrepareFileRequest.builder().request_body(prep_body).build()
            sdk, opt = self._active_sdk(prefer_user=True)
            prep_resp = self._call(
                "upload_file_to_drive_prepare",
                sdk.drive.v1.file.upload_prepare,
                prep_req,
                option=opt,
            )
            prep_data = _model_to_dict(getattr(prep_resp, "data", None))
            upload_id = str(prep_data.get("upload_id") or "").strip()
            block_size = int(prep_data.get("block_size") or DEFAULT_DRIVE_CHUNK_BYTES)
            block_num = int(prep_data.get("block_num") or 0)
            if not upload_id or block_size <= 0 or block_num <= 0:
                raise FeishuAPIError(
                    f"upload_file_to_drive_prepare returned invalid metadata: {prep_data}"
                )

            for seq in range(block_num):
                start = seq * block_size
                chunk = file_bytes[start : start + block_size]
                part_body = (
                    UploadPartFileRequestBody.builder()
                    .upload_id(upload_id)
                    .seq(seq)
                    .size(len(chunk))
                    .file(io.BytesIO(chunk))
                    .build()
                )
                part_req = UploadPartFileRequest.builder().request_body(part_body).build()
                # Fresh RequestOption per request because lark_oapi mutates option.headers[Content-Type].
                sdk, opt = self._active_sdk(prefer_user=True)
                self._call(
                    f"upload_file_to_drive_part[{seq}]",
                    sdk.drive.v1.file.upload_part,
                    part_req,
                    option=opt,
                )

            finish_body = (
                UploadFinishFileRequestBody.builder()
                .upload_id(upload_id)
                .block_num(block_num)
                .build()
            )
            finish_req = UploadFinishFileRequest.builder().request_body(finish_body).build()
            sdk, opt = self._active_sdk(prefer_user=True)
            finish_resp = self._call(
                "upload_file_to_drive_finish",
                sdk.drive.v1.file.upload_finish,
                finish_req,
                option=opt,
            )
            data = _model_to_dict(getattr(finish_resp, "data", None))

        file_token = str(data.get("file_token") or "").strip()
        if not file_token:
            raise FeishuAPIError("upload_file_to_drive did not return file_token")
        return {
            "file_token": file_token,
            "url": str(data.get("url") or ""),
            "version": str(data.get("version") or ""),
        }

    def move_drive_file(
        self,
        file_token: str,
        file_type: str,
        target_folder_token: str,
    ) -> dict[str, Any]:
        body = (
            MoveFileRequestBody.builder()
            .type(file_type.strip())
            .folder_token(target_folder_token.strip())
            .build()
        )
        req = MoveFileRequest.builder().file_token(file_token.strip()).request_body(body).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "move_drive_file",
            sdk.drive.v1.file.move,
            req,
            option=opt,
        )
        return _model_to_dict(getattr(resp, "data", None))

    def delete_drive_file(self, file_token: str, file_type: str) -> dict[str, Any]:
        req = (
            DeleteFileRequest.builder()
            .file_token(file_token.strip())
            .type(file_type.strip())
            .build()
        )
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "delete_drive_file",
            sdk.drive.v1.file.delete,
            req,
            option=opt,
        )
        return _model_to_dict(getattr(resp, "data", None))

    def create_docx(self, title: str, folder_token: str = "") -> dict[str, Any]:
        body_builder = CreateDocumentRequestBody.builder().title(title.strip())
        if folder_token.strip():
            body_builder = body_builder.folder_token(folder_token.strip())
        req = CreateDocumentRequest.builder().request_body(body_builder.build()).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "create_docx",
            sdk.docx.v1.document.create,
            req,
            option=opt,
        )
        doc = getattr(getattr(resp, "data", None), "document", None)
        return _model_to_dict(doc)

    def list_wiki_spaces(
        self,
        *,
        page_size: int = 20,
        page_token: str = "",
    ) -> dict[str, Any]:
        builder = ListSpaceRequest.builder().page_size(max(1, min(50, page_size)))
        if page_token.strip():
            builder = builder.page_token(page_token.strip())
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "list_wiki_spaces",
            sdk.wiki.v2.space.list,
            builder.build(),
            option=opt,
        )
        data = getattr(resp, "data", None)
        items = [_model_to_dict(it) for it in (getattr(data, "items", None) or [])]
        return {
            "items": items,
            "has_more": bool(getattr(data, "has_more", False)),
            "page_token": getattr(data, "page_token", None) or "",
        }

    def list_wiki_nodes(
        self,
        space_id: str,
        *,
        parent_node_token: str = "",
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        builder = (
            ListSpaceNodeRequest.builder()
            .space_id(space_id.strip())
            .page_size(max(1, min(50, page_size)))
        )
        if parent_node_token.strip():
            builder = builder.parent_node_token(parent_node_token.strip())
        if page_token.strip():
            builder = builder.page_token(page_token.strip())
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "list_wiki_nodes",
            sdk.wiki.v2.space_node.list,
            builder.build(),
            option=opt,
        )
        data = getattr(resp, "data", None)
        items = [_model_to_dict(it) for it in (getattr(data, "items", None) or [])]
        return {
            "items": items,
            "has_more": bool(getattr(data, "has_more", False)),
            "page_token": getattr(data, "page_token", None) or "",
        }

    # ------------------------------------------------------------------
    # Cloud Drive Import (Local Excel/CSV -> Native Feishu Sheet)
    # ------------------------------------------------------------------
    def upload_import_media(
        self,
        file_name: str,
        file_bytes: bytes,
        *,
        obj_type: str = "sheet",
        file_extension: str = "xlsx",
    ) -> str:
        extra = json.dumps(
            {"obj_type": obj_type.strip(), "file_extension": file_extension.strip().lower()},
            ensure_ascii=False,
        )
        body = (
            UploadAllMediaRequestBody.builder()
            .file_name(file_name)
            .parent_type("ccm_import_open")
            .size(len(file_bytes))
            .extra(extra)
            .file(io.BytesIO(file_bytes))
            .build()
        )
        req = UploadAllMediaRequest.builder().request_body(body).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "upload_import_media",
            sdk.drive.v1.media.upload_all,
            req,
            option=opt,
        )
        file_token = getattr(getattr(resp, "data", None), "file_token", None)
        if not file_token:
            raise FeishuAPIError("upload_import_media succeeded without returning file_token")
        return str(file_token)

    def create_import_task(
        self,
        *,
        file_token: str,
        file_extension: str,
        target_type: str = "sheet",
        file_name: str,
        mount_folder_token: str = "",
    ) -> dict[str, Any]:
        point = (
            ImportTaskMountPoint.builder()
            .mount_type(1)
            .mount_key(mount_folder_token.strip())
            .build()
        )
        task = (
            ImportTask.builder()
            .file_extension(file_extension.strip().lower())
            .file_token(file_token.strip())
            .type(target_type.strip().lower())
            .file_name(file_name.strip())
            .point(point)
            .build()
        )
        req = CreateImportTaskRequest.builder().request_body(task).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "create_import_task",
            sdk.drive.v1.import_task.create,
            req,
            option=opt,
        )
        return _model_to_dict(getattr(resp, "data", None))

    def get_import_task(self, ticket: str) -> dict[str, Any]:
        req = GetImportTaskRequest.builder().ticket(ticket.strip()).build()
        sdk, opt = self._active_sdk(prefer_user=True)
        resp = self._call(
            "get_import_task",
            sdk.drive.v1.import_task.get,
            req,
            option=opt,
        )
        result = getattr(getattr(resp, "data", None), "result", None)
        return _model_to_dict(result)

    # ------------------------------------------------------------------
    # Feishu Spreadsheets (Sheets v2 + v3)
    # ------------------------------------------------------------------
    def create_spreadsheet(self, title: str, folder_token: str = "") -> dict[str, Any]:
        body: dict[str, Any] = {"title": title.strip()}
        if folder_token.strip():
            body["folder_token"] = folder_token.strip()
        data = self._raw_user_http(
            "POST",
            "/open-apis/sheets/v3/spreadsheets",
            action="create_spreadsheet",
            json_body=body,
        )
        sheet_obj = data.get("spreadsheet")
        return sheet_obj if isinstance(sheet_obj, dict) else data

    def get_spreadsheet(self, spreadsheet_token: str) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        data = self._raw_user_http(
            "GET",
            f"/open-apis/sheets/v3/spreadsheets/{tok}",
            action="get_spreadsheet",
        )
        sheet_obj = data.get("spreadsheet")
        return sheet_obj if isinstance(sheet_obj, dict) else data

    def update_spreadsheet_title(self, spreadsheet_token: str, title: str) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "PATCH",
            f"/open-apis/sheets/v3/spreadsheets/{tok}",
            action="update_spreadsheet_title",
            json_body={"title": title.strip()},
        )

    def query_sheets(self, spreadsheet_token: str) -> list[dict[str, Any]]:
        tok = quote(spreadsheet_token.strip(), safe="")
        data = self._raw_user_http(
            "GET",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/query",
            action="query_sheets",
        )
        sheets = data.get("sheets")
        return [s for s in sheets if isinstance(s, dict)] if isinstance(sheets, list) else []

    def read_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        *,
        value_render_option: str = "ToString",
        date_time_render_option: str = "FormattedString",
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        enc_range = quote(range_str.strip(), safe="!:")
        return self._raw_user_http(
            "GET",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values/{enc_range}",
            action="read_sheet_values",
            params={
                "valueRenderOption": value_render_option,
                "dateTimeRenderOption": date_time_render_option,
            },
        )

    def batch_read_sheet_values(
        self,
        spreadsheet_token: str,
        ranges: list[str],
        *,
        value_render_option: str = "ToString",
        date_time_render_option: str = "FormattedString",
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "GET",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values_batch_get",
            action="batch_read_sheet_values",
            params={
                "ranges": ",".join(r.strip() for r in ranges if r.strip()),
                "valueRenderOption": value_render_option,
                "dateTimeRenderOption": date_time_render_option,
            },
        )

    def write_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "PUT",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values",
            action="write_sheet_values",
            json_body={"valueRange": {"range": range_str.strip(), "values": values}},
        )

    def batch_write_sheet_values(
        self,
        spreadsheet_token: str,
        value_ranges: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values_batch_update",
            action="batch_write_sheet_values",
            json_body={"valueRanges": value_ranges},
        )

    def append_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
        *,
        insert_data_option: str = "INSERT_ROWS",
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values_append",
            action="append_sheet_values",
            params={"insertDataOption": insert_data_option},
            json_body={"valueRange": {"range": range_str.strip(), "values": values}},
        )

    def prepend_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/values_prepend",
            action="prepend_sheet_values",
            json_body={"valueRange": {"range": range_str.strip(), "values": values}},
        )

    def style_sheet_cells(
        self,
        spreadsheet_token: str,
        range_str: str,
        style: dict[str, Any],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "PUT",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/style",
            action="style_sheet_cells",
            json_body={"appendStyle": {"range": range_str.strip(), "style": style}},
        )

    def batch_style_sheet_cells(
        self,
        spreadsheet_token: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "PUT",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/styles_batch_update",
            action="batch_style_sheet_cells",
            json_body={"data": items},
        )

    def merge_sheet_cells(
        self,
        spreadsheet_token: str,
        range_str: str,
        *,
        merge_type: str = "MERGE_ALL",
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/merge_cells",
            action="merge_sheet_cells",
            json_body={"range": range_str.strip(), "mergeType": merge_type},
        )

    def unmerge_sheet_cells(
        self,
        spreadsheet_token: str,
        range_str: str,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/unmerge_cells",
            action="unmerge_sheet_cells",
            json_body={"range": range_str.strip()},
        )

    def batch_update_sheets(
        self,
        spreadsheet_token: str,
        requests: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/sheets_batch_update",
            action="batch_update_sheets",
            json_body={"requests": requests},
        )

    def insert_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        inherit_style: str = "",
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        body: dict[str, Any] = {
            "dimension": {
                "sheetId": sheet_id.strip(),
                "majorDimension": major_dimension,
                "startIndex": int(start_index),
                "endIndex": int(end_index),
            }
        }
        if inherit_style:
            body["inheritStyle"] = inherit_style
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/insert_dimension_range",
            action="insert_sheet_dimension",
            json_body=body,
        )

    def add_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        length: int,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/dimension_range",
            action="add_sheet_dimension",
            json_body={
                "dimension": {
                    "sheetId": sheet_id.strip(),
                    "majorDimension": major_dimension,
                    "length": int(length),
                }
            },
        )

    def update_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        fixed_size: int | None = None,
        visible: bool | None = None,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        props: dict[str, Any] = {}
        if fixed_size is not None:
            props["fixedSize"] = int(fixed_size)
        if visible is not None:
            props["visible"] = bool(visible)
        return self._raw_user_http(
            "PUT",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/dimension_range",
            action="update_sheet_dimension",
            json_body={
                "dimension": {
                    "sheetId": sheet_id.strip(),
                    "majorDimension": major_dimension,
                    "startIndex": int(start_index),
                    "endIndex": int(end_index),
                },
                "dimensionProperties": props,
            },
        )

    def delete_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        return self._raw_user_http(
            "DELETE",
            f"/open-apis/sheets/v2/spreadsheets/{tok}/dimension_range",
            action="delete_sheet_dimension",
            json_body={
                "dimension": {
                    "sheetId": sheet_id.strip(),
                    "majorDimension": major_dimension,
                    "startIndex": int(start_index),
                    "endIndex": int(end_index),
                }
            },
        )

    def move_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        destination_index: int,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/move_dimension",
            action="move_sheet_dimension",
            json_body={
                "source": {
                    "major_dimension": major_dimension,
                    "start_index": int(start_index),
                    "end_index": int(end_index),
                },
                "destination_index": int(destination_index),
            },
        )

    def find_in_sheet(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        find_text: str,
        range_str: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        cond: dict[str, Any] = {
            "range": range_str or sheet_id.strip(),
            "match_case": bool(match_case),
            "match_entire_cell": bool(match_entire_cell),
            "search_by_regex": bool(search_by_regex),
            "include_formulas": bool(include_formulas),
        }
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/find",
            action="find_in_sheet",
            json_body={"find_condition": cond, "find": find_text},
        )

    def replace_in_sheet(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        find_text: str,
        replacement: str,
        range_str: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        cond: dict[str, Any] = {
            "range": range_str or sheet_id.strip(),
            "match_case": bool(match_case),
            "match_entire_cell": bool(match_entire_cell),
            "search_by_regex": bool(search_by_regex),
            "include_formulas": bool(include_formulas),
        }
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/replace",
            action="replace_in_sheet",
            json_body={
                "find_condition": cond,
                "find": find_text,
                "replacement": replacement,
            },
        )

    def get_sheet_filter(self, spreadsheet_token: str, sheet_id: str) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        return self._raw_user_http(
            "GET",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/filter",
            action="get_sheet_filter",
        )

    def create_sheet_filter(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        range_str: str,
        col: str = "",
        condition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        body: dict[str, Any] = {"range": range_str.strip()}
        if col.strip():
            body["col"] = col.strip().upper()
        if isinstance(condition, dict) and condition:
            body["condition"] = condition
        return self._raw_user_http(
            "POST",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/filter",
            action="create_sheet_filter",
            json_body=body,
        )

    def update_sheet_filter(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        col: str,
        condition: dict[str, Any],
    ) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        return self._raw_user_http(
            "PUT",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/filter",
            action="update_sheet_filter",
            json_body={"col": col.strip().upper(), "condition": condition},
        )

    def delete_sheet_filter(self, spreadsheet_token: str, sheet_id: str) -> dict[str, Any]:
        tok = quote(spreadsheet_token.strip(), safe="")
        sid = quote(sheet_id.strip(), safe="")
        return self._raw_user_http(
            "DELETE",
            f"/open-apis/sheets/v3/spreadsheets/{tok}/sheets/{sid}/filter",
            action="delete_sheet_filter",
        )

    # ------------------------------------------------------------------
    # Credential Verification
    # ------------------------------------------------------------------
    def verify_credentials(self) -> dict[str, Any]:
        self.settings.require_feishu_secrets()
        req = (
            InternalTenantAccessTokenRequest.builder()
            .request_body(
                InternalTenantAccessTokenRequestBody.builder()
                .app_id(self.settings.secrets.app_id)
                .app_secret(self.settings.secrets.app_secret)
                .build()
            )
            .build()
        )
        resp = self._call(
            "verify_credentials",
            self._client.auth.v3.tenant_access_token.internal,
            req,
        )
        expire: int | None = getattr(getattr(resp, "data", None), "expire", None)
        if expire is None:
            raw = getattr(resp, "raw", None)
            raw_content = getattr(raw, "content", None)
            if isinstance(raw_content, (bytes, bytearray)):
                try:
                    parsed = json.loads(raw_content.decode("utf-8"))
                    if isinstance(parsed, dict) and isinstance(parsed.get("expire"), int):
                        expire = parsed["expire"]
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
        return {
            "ok": True,
            "domain": self.settings.feishu.domain,
            "expire": expire,
        }
