"""Configuration and secrets management using Pydantic v2 + YAML + dotenv."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator, model_validator

from feishu_agent.exceptions import AuthorizationError, ConfigError


class AppConfig(BaseModel):
    db_path: str = "./data/feishu_agent.db"
    media_dir: str = "./data/media"
    log_level: str = "INFO"
    max_concurrency: int = Field(default=3, ge=1, le=32)


class FeishuConfig(BaseModel):
    domain: Literal["feishu", "lark"] = "feishu"
    allowed_open_ids: list[str] = Field(default_factory=list)
    allow_group_at: bool = True
    require_group_mention: bool = True
    # Group session isolation:
    # - "thread": each topic / reply thread in a group gets its own independent agy conversation & replies in thread
    # - "chat": all messages in the same group share a single agy conversation
    group_session_scope: Literal["chat", "thread"] = "thread"
    # Default Feishu group/topic chat_id used when `/topic <title>` is invoked from a P2P chat
    # (empty = fallback to the most recently active group chat_id).
    default_topic_chat_id: str = ""
    # High-risk action types allowed to execute directly without approval cards.
    # Valid entries: "move_drive_file", "delete_drive_file", "replace_block", "delete_blocks", or "all"
    auto_approve_actions: list[str] = Field(default_factory=list)
    allowed_chat_ids: list[str] = Field(default_factory=list)
    # Extra local directories from which `send_image_to_chat` is allowed to read raster images
    # (in addition to the active workspace, turn media dir, and configured agy brain/ dirs).
    send_image_allowed_dirs: list[str] = Field(default_factory=list)
    # Completion notification strategy so finished long tasks/goals trigger Feishu push/popup/unread:
    # - "new_card": send a brand-new final card (with config.summary + @requester in groups)
    #               and recall/collapse the temporary progress card.
    # - "ping":     patch progress card in-place, then send a concise 1-line notification text.
    # - "patch_only": legacy silent in-place patch only.
    completion_notify_mode: Literal["new_card", "ping", "patch_only"] = "new_card"
    # Recall temporary progress card via `im.v1.message.delete` when completion_notify_mode="new_card"
    # (if false or recall fails, collapses the progress card into a compact 1-line grey card instead).
    recall_progress_card: bool = True
    # Minimum elapsed seconds before triggering a new-message notification on normal replies/compact.
    # Quick replies (< threshold) patch quietly; errors, timeouts, and /goal check-ins always notify.
    notify_min_seconds: float = Field(default=6.0, ge=0.0, le=3600.0)
    # In group / topic chats, @mention the requester on completion notifications for strong alerts.
    notify_mention_in_group: bool = True
    # Merge consecutive queued user messages (sent while a turn is running) into a single
    # combined follow-up turn when the active turn finishes (false = run one turn per message).
    queue_merge_messages: bool = True
    # When follow-up messages are queued behind a running turn in `new_card` mode, patch the
    # finishing turn in-place so Q1->A1->Q2->A2 stays strictly ordered, and carry the popup
    # notification forward to the final turn in the chain.
    preserve_reply_order_on_queue: bool = True
    # Prepend a compact `> 💬 回复：「...」` quote line on final cards when other messages
    # interleaved between the user's question and the delivered reply card.
    quote_prompt_on_interleave: bool = True
    # Automatically render & send a high-DPI distributed collaboration graph PNG into the chat
    # when a `/swarm <task>` turn completes with >= 2 members.
    swarm_auto_graph: bool = True
    card_update_interval_seconds: float = Field(default=1.2, ge=0.2, le=10.0)
    approval_ttl_minutes: int = Field(default=30, ge=1, le=1440)


class WorkspaceEntry(BaseModel):
    path: str
    description: str = ""


class WorkspacesConfig(BaseModel):
    default: str = ""
    items: dict[str, WorkspaceEntry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_default(self) -> WorkspacesConfig:
        if self.items and self.default and self.default not in self.items:
            raise ValueError(
                f"workspaces.default '{self.default}' not found in workspaces.items"
            )
        if self.items and not self.default:
            self.default = next(iter(self.items))
        return self


class DocEntry(BaseModel):
    target: str
    description: str = ""


class DocsConfig(BaseModel):
    default: str = ""
    restrict_writes_to_configured: bool = False
    items: dict[str, DocEntry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_default(self) -> DocsConfig:
        if self.items and self.default and self.default not in self.items:
            raise ValueError(f"docs.default '{self.default}' not found in docs.items")
        if self.items and not self.default:
            self.default = next(iter(self.items))
        return self


class AgyConfig(BaseModel):
    binary: str = "agy"
    # Optional explicit account-name -> binary-path mapping (merged with auto-discovered agy2..agyN profiles).
    accounts: dict[str, str] = Field(default_factory=dict)
    # Execution mode in print mode: "accept-edits" (default, avoids Ubuntu AppArmor userns warning),
    # "auto", "plan", or "" (omit --mode).
    mode: Literal["", "auto", "accept-edits", "plan"] = "accept-edits"
    # Disabled by default so headless turns have full local debugging access without --sandbox/AppArmor blocks.
    sandbox: bool = False
    # Pass `--dangerously-skip-permissions` so headless turns never stall on local permission prompts.
    dangerously_skip_permissions: bool = True
    # Allow unrestricted local file read/write/command debugging (`read_file(*)`, `write_file(*)`,
    # `command(*)`, `read_url(*)`, `execute_url(*)`) in `--settings` permissions.allow.
    # High-risk Feishu doc/drive writes still remain gated by `propose_*` and `auto_approve_actions`.
    allow_all_local_files: bool = True
    # Extra local directories added via repeatable `--add-dir <path>`.
    add_dirs: list[str] = Field(default_factory=list)
    # Additional fine-grained `agy` permission allow rules merged into `--settings`.
    extra_permission_allows: list[str] = Field(default_factory=list)
    model: str = ""
    # Optional default model used ONLY for persistent periodic `/goal` check-ins when a goal does
    # not specify its own `model_override` (e.g. "gemini-helium-xhigh" or "he"). Scheduled
    # `agent_alarm` tasks (e.g. daily diary / weekly report) and human chat turns ignore this
    # and continue using the session/default model unless explicitly overridden per alarm.
    goal_model: str = ""
    effort: Literal["", "none", "low", "medium", "high", "xhigh", "max"] = ""
    # Optional hard timeout (seconds) per agent turn (`0` = unlimited, waits until turn completes; `/cancel` aborts anytime).
    timeout_seconds: int = Field(default=0, ge=0, le=86400)
    # Use persistent `agy acp` stdio JSON-RPC server for `/swarm <task>` so workers survive
    # across coordinator replies and mid-Swarm chat messages wake coordinator without killing workers.
    swarm_use_acp: bool = True
    # Optional hard timeout (seconds) for a `/swarm <task>` session (`0` = unlimited; `/cancel` aborts anytime).
    swarm_timeout_seconds: int = Field(default=0, ge=0, le=86400)
    # Timeout written to `~/.gemini/config/mcp_config.json` (`timeoutSeconds`) by `install-mcp`.
    mcp_timeout_seconds: int = Field(default=600, ge=30, le=3600)
    mcp_server_name: str = "feishu-docs"
    disable_slash_commands: bool = True
    strip_env_prefixes: list[str] = Field(default_factory=lambda: ["FEISHU_", "LARK_"])


class McpServerConfig(BaseModel):
    # Embed a singleton Streamable HTTP MCP server inside `feishu-agent run` so all local `agy`
    # sessions share one process instead of spawning a per-session stdio subprocess.
    embed_in_run: bool = True
    # Default transport registered by `feishu-agent install-mcp`:
    # - "http":  shared local Streamable HTTP endpoint (recommended)
    # - "stdio": legacy per-session stdio subprocess (`feishu-agent mcp-server`)
    transport: Literal["http", "stdio"] = "http"
    # Bind address and port for the local Streamable HTTP MCP server (loopback recommended).
    host: str = "127.0.0.1"
    port: int = Field(default=8766, ge=1, le=65535)
    path: str = "/mcp"
    # Stateless Streamable HTTP avoids session expiry and survives `feishu-agent` restarts cleanly.
    stateless: bool = True
    # Return plain application/json responses instead of SSE streams when True.
    json_response: bool = False

    @field_validator("host", mode="before")
    @classmethod
    def _normalize_host(cls, value: str) -> str:
        cleaned = (value or "").strip()
        return cleaned or "127.0.0.1"

    @field_validator("path", mode="before")
    @classmethod
    def _normalize_path(cls, value: str) -> str:
        cleaned = (value or "").strip() or "/mcp"
        if not cleaned.startswith("/"):
            cleaned = "/" + cleaned
        return cleaned

    @property
    def connect_host(self) -> str:
        if self.host in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return self.host

    @property
    def base_url(self) -> str:
        host = self.connect_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{self.port}"

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url}{self.path}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/healthz"


class ConversationsConfig(BaseModel):
    enabled: bool = True
    allow_send: bool = True
    # Default cross-session delivery mode when `send_to_local_conversation` is called with delivery="auto":
    # - "auto": prefer live tmux pane if found, else detached async subprocess (non-blocking)
    # - "tmux": require and inject directly into the target conversation's live tmux pane
    # - "async": spawn a detached background headless agy turn (non-blocking)
    # - "sync": block and wait for reply (only recommended for quick one-line questions)
    default_send_mode: Literal["auto", "tmux", "async", "sync"] = "auto"
    # Maximum wait timeout (seconds) when a caller explicitly uses synchronous `wait=true` / `delivery="sync"`.
    sync_send_timeout_seconds: int = Field(default=180, ge=15, le=3600)
    app_data_dirs: list[str] = Field(
        default_factory=lambda: [
            "~/.gemini/antigravity-cli",
            "~/.gemini/antigravity",
        ]
    )


class SecretsConfig(BaseModel):
    app_id: str = ""
    app_secret: str = ""
    encrypt_key: str = ""
    verification_token: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(
            self.app_id
            and self.app_secret
            and not self.app_id.startswith("cli_xxxx")
            and not self.app_secret.startswith("xxxx")
        )


class Settings(BaseModel):
    """Complete resolved runtime settings for feishu-agent."""

    base_dir: Path
    config_path: Path
    app: AppConfig = Field(default_factory=AppConfig)
    feishu: FeishuConfig = Field(default_factory=FeishuConfig)
    workspaces: WorkspacesConfig = Field(default_factory=WorkspacesConfig)
    docs: DocsConfig = Field(default_factory=DocsConfig)
    agy: AgyConfig = Field(default_factory=AgyConfig)
    mcp: McpServerConfig = Field(default_factory=McpServerConfig)
    conversations: ConversationsConfig = Field(default_factory=ConversationsConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)

    @field_validator("base_dir", "config_path", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @property
    def resolved_db_path(self) -> Path:
        p = Path(self.app.db_path).expanduser()
        return p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def resolved_media_dir(self) -> Path:
        p = Path(self.app.media_dir).expanduser()
        return p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()

    def resolve_workspace_path(self, name: str) -> Path:
        entry = self.workspaces.items.get(name)
        if entry is None:
            raise AuthorizationError(
                f"Workspace '{name}' is not in the configured whitelist. "
                f"Available: {', '.join(sorted(self.workspaces.items)) or '(none)'}"
            )
        p = Path(entry.path).expanduser()
        return p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()

    def get_default_workspace_name(self) -> str:
        if not self.workspaces.default:
            raise ConfigError("No default workspace configured in workspaces.items")
        return self.workspaces.default

    def get_doc_entry(self, alias: str) -> DocEntry | None:
        return self.docs.items.get(alias)

    def get_default_doc_alias(self) -> str:
        return self.docs.default

    def is_sender_allowed(self, open_id: str) -> bool:
        if not open_id:
            return False
        return open_id in self.feishu.allowed_open_ids

    def is_chat_allowed(self, chat_id: str, chat_type: str) -> bool:
        if chat_type == "group" and not self.feishu.allow_group_at:
            return False
        if chat_type == "group" and self.feishu.allowed_chat_ids:
            return chat_id in self.feishu.allowed_chat_ids
        return True

    def is_action_auto_approved(
        self,
        action_type: str,
        *,
        session_override: str | None = None,
    ) -> bool:
        """Determine whether a high-risk action type may execute directly without approval."""
        override = (session_override or "").strip().lower()
        if override == "off":
            return False
        if override in ("on", "all"):
            return True
        if override == "move":
            return action_type == "move_drive_file"
        configured = {a.strip().lower() for a in self.feishu.auto_approve_actions if a.strip()}
        return "all" in configured or action_type.lower() in configured

    def require_feishu_secrets(self) -> None:
        if not self.secrets.is_configured:
            raise ConfigError(
                "FEISHU_APP_ID and FEISHU_APP_SECRET must be set in .env or environment variables."
            )


def _load_env_mapping(env_file: Path | None) -> dict[str, str]:
    merged: dict[str, str] = {}
    if env_file is not None and env_file.is_file():
        for k, v in dotenv_values(env_file).items():
            if k and v is not None:
                merged[k] = v
    # Process environment overrides .env file
    for k, v in os.environ.items():
        merged[k] = v
    return merged


def load_settings(
    config_path: str | Path | None = None,
    env_file: str | Path | None = None,
) -> Settings:
    """Load YAML configuration and .env secrets into a validated Settings instance."""
    raw_cfg_path = (
        Path(config_path)
        if config_path is not None
        else Path(os.environ.get("FEISHU_AGENT_CONFIG", "config.yaml"))
    )
    resolved_cfg_path = raw_cfg_path.expanduser().resolve()
    base_dir = resolved_cfg_path.parent

    if not resolved_cfg_path.is_file():
        raise ConfigError(
            f"Config file not found: {resolved_cfg_path}. "
            "Run `feishu-agent init-config` or copy config.example.yaml to config.yaml."
        )

    try:
        raw_yaml = yaml.safe_load(resolved_cfg_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config {resolved_cfg_path}: {exc}") from exc

    if not isinstance(raw_yaml, dict):
        raise ConfigError(f"Config file {resolved_cfg_path} must contain a YAML mapping.")

    resolved_env_file = (
        Path(env_file).expanduser().resolve()
        if env_file is not None
        else (base_dir / ".env")
    )
    env_map = _load_env_mapping(resolved_env_file)

    secrets = SecretsConfig(
        app_id=env_map.get("FEISHU_APP_ID", "").strip(),
        app_secret=env_map.get("FEISHU_APP_SECRET", "").strip(),
        encrypt_key=env_map.get("FEISHU_ENCRYPT_KEY", "").strip(),
        verification_token=env_map.get("FEISHU_VERIFICATION_TOKEN", "").strip(),
    )

    try:
        return Settings(
            base_dir=base_dir,
            config_path=resolved_cfg_path,
            app=raw_yaml.get("app", {}),
            feishu=raw_yaml.get("feishu", {}),
            workspaces=raw_yaml.get("workspaces", {}),
            docs=raw_yaml.get("docs", {}),
            agy=raw_yaml.get("agy", {}),
            mcp=raw_yaml.get("mcp", {}),
            conversations=raw_yaml.get("conversations", {}),
            secrets=secrets,
        )
    except Exception as exc:
        raise ConfigError(f"Invalid configuration in {resolved_cfg_path}: {exc}") from exc
