"""Feishu OAuth 2.0 user_access_token manager with offline_access auto-refresh and local callback server."""

from __future__ import annotations

import fcntl
import html
import logging
import secrets
import threading
import urllib.parse
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx

from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAPIError
from feishu_agent.models import UserOAuthToken
from feishu_agent.storage.store import StateStore, iso_utc, utc_now

logger = logging.getLogger(__name__)

DEFAULT_USER_OAUTH_SCOPES: tuple[str, ...] = (
    "offline_access",
    "drive:drive",
    "drive:drive:readonly",
    "drive:drive.search:readonly",
    "space:document:retrieve",
    "search:docs:read",
    "docx:document",
    "docx:document:readonly",
    "wiki:wiki",
    "wiki:wiki:readonly",
    "sheets:spreadsheet",
    "sheets:spreadsheet:readonly",
)

_REFRESH_BUFFER_SECONDS = 300


def _accounts_origin(domain: str) -> str:
    return "https://accounts.larksuite.com" if domain == "lark" else "https://accounts.feishu.cn"


def _open_origin(domain: str) -> str:
    return "https://open.larksuite.com" if domain == "lark" else "https://open.feishu.cn"


def build_authorize_url(
    *,
    app_id: str,
    redirect_uri: str,
    state: str,
    domain: str = "feishu",
    scopes: tuple[str, ...] | list[str] = DEFAULT_USER_OAUTH_SCOPES,
) -> str:
    """Build the Feishu/Lark OAuth 2.0 authorization URL requesting offline_access + Drive/Docx/Wiki/Sheets."""
    params = {
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "state": state,
    }
    return f"{_accounts_origin(domain)}/open-apis/authen/v1/authorize?{urllib.parse.urlencode(params)}"


class FeishuUserAuthManager:
    """Thread- and multi-process-safe user_access_token lifecycle manager backed by SQLite."""

    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        *,
        account_key: str = "default",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.settings = settings
        self.store = store
        self.account_key = account_key
        self.timeout_seconds = timeout_seconds
        self._lock_path = Path(f"{store.db_path}.oauth.lock")
        self._thread_lock = threading.RLock()

    @contextmanager
    def _interprocess_lock(self):
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock, self._lock_path.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _token_endpoint(self) -> str:
        return f"{_open_origin(self.settings.feishu.domain)}/open-apis/authen/v2/oauth/token"

    @staticmethod
    def _parse_token_response(payload: dict[str, Any], previous_refresh: str = "") -> UserOAuthToken:
        code = payload.get("code")
        if code not in (None, 0):
            err = payload.get("error_description") or payload.get("msg") or payload.get("error") or str(payload)
            raise FeishuAPIError(f"OAuth token request failed: {err}", code=int(code))
        if payload.get("error"):
            err = payload.get("error_description") or payload.get("error")
            raise FeishuAPIError(f"OAuth token error: {err}")

        access_token = str(payload.get("access_token") or "").strip()
        if not access_token:
            raise FeishuAPIError(f"OAuth token response missing access_token: {payload}")

        refresh_token = str(payload.get("refresh_token") or previous_refresh or "").strip()
        expires_in = int(payload.get("expires_in") or 7200)
        refresh_expires_in = int(
            payload.get("refresh_token_expires_in")
            or payload.get("refresh_expires_in")
            or 0
        )
        now = utc_now()
        expires_at = iso_utc(now + timedelta(seconds=max(60, expires_in)))
        refresh_expires_at = (
            iso_utc(now + timedelta(seconds=refresh_expires_in))
            if refresh_expires_in > 0
            else ""
        )
        return UserOAuthToken(
            access_token=access_token,
            refresh_token=refresh_token,
            scope=str(payload.get("scope") or ""),
            expires_at=expires_at,
            refresh_expires_at=refresh_expires_at,
            updated_at=iso_utc(now),
        )

    def exchange_code(self, code: str, redirect_uri: str) -> UserOAuthToken:
        """Exchange an OAuth authorization code for user_access_token + refresh_token and persist."""
        self.settings.require_feishu_secrets()
        body = {
            "grant_type": "authorization_code",
            "client_id": self.settings.secrets.app_id,
            "client_secret": self.settings.secrets.app_secret,
            "code": code,
            "redirect_uri": redirect_uri,
        }
        try:
            resp = httpx.post(
                self._token_endpoint(),
                json=body,
                headers={"Content-Type": "application/json; charset=utf-8"},
                timeout=self.timeout_seconds,
            )
            data = resp.json()
        except Exception as exc:
            raise FeishuAPIError(f"Failed to exchange OAuth code: {exc}") from exc

        token = self._parse_token_response(data)
        token = token.model_copy(update={"account_key": self.account_key})
        with self._interprocess_lock():
            return self.store.upsert_oauth_token(token)

    def _refresh_locked(self, current: UserOAuthToken) -> UserOAuthToken:
        if not current.refresh_token:
            raise FeishuAPIError(
                "User OAuth token expired and no refresh_token is available. "
                "Re-run `feishu-agent auth-user` (ensure `offline_access` scope is enabled)."
            )
        self.settings.require_feishu_secrets()
        body = {
            "grant_type": "refresh_token",
            "client_id": self.settings.secrets.app_id,
            "client_secret": self.settings.secrets.app_secret,
            "refresh_token": current.refresh_token,
        }
        try:
            resp = httpx.post(
                self._token_endpoint(),
                json=body,
                headers={"Content-Type": "application/json; charset=utf-8"},
                timeout=self.timeout_seconds,
            )
            data = resp.json()
        except Exception as exc:
            raise FeishuAPIError(f"Failed to refresh Feishu user_access_token: {exc}") from exc

        refreshed = self._parse_token_response(data, previous_refresh=current.refresh_token)
        refreshed = refreshed.model_copy(update={"account_key": self.account_key})
        return self.store.upsert_oauth_token(refreshed)

    def get_valid_access_token(self) -> str | None:
        """Return a valid user_access_token (refreshing automatically if near expiry), or None."""
        current = self.store.get_oauth_token(self.account_key)
        if current is None:
            return None

        now = utc_now()
        try:
            exp = datetime.fromisoformat(current.expires_at)
        except ValueError:
            exp = now - timedelta(seconds=1)

        if exp > now + timedelta(seconds=_REFRESH_BUFFER_SECONDS):
            return current.access_token

        # Acquire cross-process exclusive lock and re-read before refreshing (refresh_token is single-use)
        with self._interprocess_lock():
            latest = self.store.get_oauth_token(self.account_key)
            if latest is None:
                return None
            try:
                latest_exp = datetime.fromisoformat(latest.expires_at)
            except ValueError:
                latest_exp = now - timedelta(seconds=1)
            if latest_exp > utc_now() + timedelta(seconds=_REFRESH_BUFFER_SECONDS):
                return latest.access_token
            refreshed = self._refresh_locked(latest)
            logger.info("Refreshed Feishu user_access_token (expires_at=%s)", refreshed.expires_at)
            return refreshed.access_token

    def get_status(self) -> dict[str, Any]:
        """Return non-secret OAuth status summary for `doctor` and `/status`."""
        tok = self.store.get_oauth_token(self.account_key)
        if tok is None:
            return {"authorized": False}
        now = utc_now()
        try:
            exp = datetime.fromisoformat(tok.expires_at)
            access_valid = exp > now
        except ValueError:
            access_valid = False
        refresh_valid = bool(tok.refresh_token)
        if tok.refresh_expires_at:
            with suppress(ValueError):
                refresh_valid = datetime.fromisoformat(tok.refresh_expires_at) > now
        return {
            "authorized": True,
            "access_valid": access_valid,
            "has_refresh_token": bool(tok.refresh_token),
            "refresh_valid": refresh_valid,
            "expires_at": tok.expires_at,
            "refresh_expires_at": tok.refresh_expires_at,
            "scope": tok.scope,
        }


def run_local_oauth_flow(
    settings: Settings,
    store: StateStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    timeout_seconds: int = 300,
    scopes: tuple[str, ...] | list[str] = DEFAULT_USER_OAUTH_SCOPES,
) -> UserOAuthToken:
    """Start a temporary local callback server, print the Feishu OAuth URL, and save the token."""
    settings.require_feishu_secrets()
    redirect_uri = f"http://{host}:{port}/callback"
    state = secrets.token_urlsafe(24)
    auth_url = build_authorize_url(
        app_id=settings.secrets.app_id,
        redirect_uri=redirect_uri,
        state=state,
        domain=settings.feishu.domain,
        scopes=scopes,
    )

    manager = FeishuUserAuthManager(settings, store)
    result_box: dict[str, Any] = {}
    done_evt = threading.Event()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Not Found")
                return
            qs = urllib.parse.parse_qs(parsed.query)
            err = (qs.get("error") or [""])[0]
            if err:
                result_box["error"] = f"Authorization denied/failed: {err}"
                self._respond(400, f"授权失败：{html.escape(err)}")
                done_evt.set()
                return
            got_state = (qs.get("state") or [""])[0]
            code = (qs.get("code") or [""])[0]
            if got_state != state or not code:
                result_box["error"] = "Invalid OAuth state or missing code."
                self._respond(400, "无效的回调参数（state 不匹配或缺少 code）。")
                done_evt.set()
                return
            try:
                token = manager.exchange_code(code, redirect_uri)
            except Exception as exc:
                result_box["error"] = str(exc)
                self._respond(500, f"换取 Token 失败：{html.escape(str(exc))}")
                done_evt.set()
                return

            result_box["token"] = token
            self._respond(
                200,
                "✅ 飞书用户授权成功！云空间与云文档权限已写入本地安全存储（支持自动续期），可关闭此页面。",
            )
            done_evt.set()

        def _respond(self, status_code: int, message: str) -> None:
            body = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<title>Feishu Agent OAuth</title></head>"
                "<body style='font-family:sans-serif;max-width:600px;margin:48px auto;padding:24px;'>"
                f"<h2>{message}</h2></body></html>"
            ).encode()
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer((host, port), _CallbackHandler)
    server.timeout = 0.5

    print("\n" + "=" * 72, flush=True)
    print("飞书用户身份 OAuth 授权监听已启动：", flush=True)
    print(f"  本地回调地址: {redirect_uri}", flush=True)
    print("\n请在浏览器中打开以下链接并点击「同意授权」：\n", flush=True)
    print(f"  {auth_url}\n", flush=True)
    print("=" * 72 + "\n", flush=True)

    deadline = utc_now() + timedelta(seconds=timeout_seconds)
    try:
        while not done_evt.is_set():
            if utc_now() >= deadline:
                raise FeishuAPIError(f"OAuth authorization timed out after {timeout_seconds}s.")
            server.handle_request()
    finally:
        server.server_close()

    if "error" in result_box:
        raise FeishuAPIError(str(result_box["error"]))
    return result_box["token"]
