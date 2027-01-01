"""Configuration and secrets management using Pydantic v2 + YAML + dotenv."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator, model_validator

from feishu_agent.exceptions import AuthorizationError, ConfigError
from feishu_agent.models import (
    CAPABILITY_FIELDS as CAPABILITY_FIELDS,
)
from feishu_agent.models import (
    ROLE_PRESETS as ROLE_PRESETS,
)
from feishu_agent.models import (
    EffectiveFileAccess as EffectiveFileAccess,
)
from feishu_agent.models import (
    EffectivePermissions as EffectivePermissions,
)
from feishu_agent.models import (
    GroupFileScope as GroupFileScope,
)
from feishu_agent.models import (
    MemberCapabilities as MemberCapabilities,
)
from feishu_agent.models import (
    MemberPermissionOverrides as MemberPermissionOverrides,
)
from feishu_agent.models import (
    MemberRole as MemberRole,
)


class MemberConfig(BaseModel):
    """Per-member role assignment and optional capability overrides."""

    role: MemberRole = "member"
    display_name: str = ""
    can_chat: bool | None = None
    can_use_local_files: bool | None = None
    can_run_commands: bool | None = None
    can_access_feishu_docs: bool | None = None
    can_write_feishu_docs: bool | None = None
    can_use_local_conversations: bool | None = None
    can_manage_goals: bool | None = None
    can_use_swarm: bool | None = None
    can_admin_commands: bool | None = None
    allowed_workspaces: list[str] = Field(default_factory=list)


_SENSITIVE_SYSTEM_DIRS: tuple[Path, ...] = (
    Path("/etc"),
    Path("/root"),
    Path("/proc"),
    Path("/sys"),
)


def _sensitive_credential_dirs() -> list[Path]:
    """Return canonical forbidden system and user-credential directories."""
    home = Path.home().expanduser().resolve()
    raw_dirs = [
        *_SENSITIVE_SYSTEM_DIRS,
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".config" / "gcloud",
    ]
    resolved: list[Path] = []
    seen: set[Path] = set()
    for p in raw_dirs:
        for candidate in (p, p.resolve()):
            if candidate not in seen:
                seen.add(candidate)
                resolved.append(candidate)
    return resolved


def validate_group_allowed_paths(
    paths: list[str],
    *,
    require_existing: bool = False,
) -> list[str]:
    """Normalize, deduplicate, and validate per-group allowed local directory paths.

    Rejects filesystem root `/`, sensitive system/credential directories
    (`~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.config/gcloud`, `/etc`, `/root`, `/proc`, `/sys`)
    and any path inside them, and non-directories (always for existing regular files,
    and for missing paths when `require_existing=True`).
    """
    sensitive_dirs = _sensitive_credential_dirs()
    out: list[str] = []
    seen: set[str] = set()

    for raw in paths:
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        try:
            candidate = Path(cleaned).expanduser().resolve()
        except OSError as exc:
            raise ValueError(f"Invalid allowed path '{raw}': {exc}") from exc

        if candidate == Path(candidate.anchor) or str(candidate) == "/":
            raise ValueError(
                f"Refused allowed path '{raw}': filesystem root '/' is not permitted."
            )

        for sdir in sensitive_dirs:
            if candidate == sdir or candidate.is_relative_to(sdir):
                raise ValueError(
                    f"Refused allowed path '{raw}': sensitive directory '{sdir}' is not permitted."
                )

        if require_existing:
            if not candidate.exists():
                raise ValueError(f"Allowed path does not exist: {candidate}")
            if not candidate.is_dir():
                raise ValueError(f"Allowed path must be a directory: {candidate}")
        elif candidate.exists() and not candidate.is_dir():
            raise ValueError(f"Allowed path must be a directory: {candidate}")

        normalized = str(candidate)
        if normalized not in seen:
            seen.add(normalized)
            out.append(normalized)

    return out


GROUP_SESSION_SCOPE_ALIASES: dict[str, Literal["", "chat", "thread", "hybrid"]] = {
    "": "",
    "inherit": "",
    "default": "",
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


def normalize_group_session_scope(
    raw: str | None,
) -> Literal["", "chat", "thread", "hybrid"] | None:
    """Normalize a group `session_scope` value or Chinese alias, returning `None` if invalid."""
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    return GROUP_SESSION_SCOPE_ALIASES.get(cleaned)


class GroupPolicyConfig(BaseModel):
    """Per-group context capture, session scope, workspace, file scope, and RBAC policy."""

    enabled: bool = True
    name: str = ""
    allow_all_members: bool = False
    default_member_role: MemberRole = "member"
    default_member_overrides: MemberPermissionOverrides = Field(
        default_factory=MemberPermissionOverrides
    )
    session_scope: Literal["", "chat", "thread", "hybrid"] = ""
    workspace: str = ""
    file_scope: GroupFileScope = ""
    allowed_paths: list[str] = Field(default_factory=list)
    enforce_scope_for_admins: bool = True
    require_mention: bool | None = None
    context_enabled: bool = True
    context_max_messages: int = Field(default=50, ge=0, le=500)
    context_max_chars: int = Field(default=12000, ge=0, le=100000)
    context_backfill_on_miss: bool = True
    admins: list[str] = Field(default_factory=list)
    members: dict[str, MemberConfig] = Field(default_factory=dict)
    blocked_open_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_paths", mode="after")
    @classmethod
    def _validate_allowed_paths(cls, value: list[str]) -> list[str]:
        if not value:
            return []
        return validate_group_allowed_paths(value, require_existing=False)


_GROUP_SCALAR_FIELDS: frozenset[str] = frozenset(
    {
        "enabled",
        "name",
        "allow_all_members",
        "default_member_role",
        "session_scope",
        "workspace",
        "file_scope",
        "enforce_scope_for_admins",
        "require_mention",
        "context_enabled",
        "context_max_messages",
        "context_max_chars",
        "context_backfill_on_miss",
    }
)


def _dedupe_str_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        val = str(raw or "").strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def build_effective_permissions(
    role: MemberRole,
    *,
    overrides: MemberPermissionOverrides | MemberConfig | dict[str, Any] | None = None,
    display_name: str = "",
    allowed_workspaces: list[str] | None = None,
) -> EffectivePermissions:
    """Resolve a concrete `EffectivePermissions` from a built-in role preset plus overrides."""
    caps = ROLE_PRESETS[role].model_dump()
    resolved_name = (display_name or "").strip()
    resolved_workspaces: list[str] = (
        _dedupe_str_list(list(allowed_workspaces)) if allowed_workspaces is not None else []
    )

    if overrides is not None:
        if isinstance(overrides, BaseModel):
            ov_dict = overrides.model_dump()
        elif isinstance(overrides, dict):
            ov_dict = dict(overrides)
        else:
            ov_dict = {}

        for field_name in CAPABILITY_FIELDS:
            val = ov_dict.get(field_name)
            if val is not None:
                caps[field_name] = bool(val)

        if not resolved_name:
            cand_name = str(ov_dict.get("display_name") or "").strip()
            if cand_name:
                resolved_name = cand_name

        if allowed_workspaces is None:
            ov_ws = ov_dict.get("allowed_workspaces")
            if isinstance(ov_ws, list):
                resolved_workspaces = _dedupe_str_list([str(w) for w in ov_ws])

    return EffectivePermissions(
        role=role,
        allowed_workspaces=resolved_workspaces,
        display_name=resolved_name,
        **caps,
    )


def _apply_partial_overrides(
    base: EffectivePermissions,
    overrides: MemberPermissionOverrides | MemberConfig | dict[str, Any],
    *,
    display_name: str = "",
) -> EffectivePermissions:
    """Overlay explicitly provided capability/workspace overrides onto an existing EffectivePermissions."""
    updates: dict[str, Any] = {}
    if isinstance(overrides, BaseModel):
        ov_dict = overrides.model_dump(include=overrides.model_fields_set)
    else:
        ov_dict = dict(overrides)

    for field_name in CAPABILITY_FIELDS:
        if field_name in ov_dict and ov_dict[field_name] is not None:
            updates[field_name] = bool(ov_dict[field_name])

    if "allowed_workspaces" in ov_dict and isinstance(ov_dict["allowed_workspaces"], list):
        updates["allowed_workspaces"] = _dedupe_str_list(
            [str(w) for w in ov_dict["allowed_workspaces"]]
        )

    cleaned_name = (display_name or "").strip()
    if cleaned_name:
        updates["display_name"] = cleaned_name
    elif "display_name" in ov_dict and str(ov_dict["display_name"] or "").strip():
        updates["display_name"] = str(ov_dict["display_name"]).strip()

    return base.model_copy(update=updates) if updates else base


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
    # - "hybrid": main chat stream (including ordinary quote-replies with empty thread_id) shares 1 group
    #             conversation, while Feishu threads ("回复话题", non-empty thread_id) & /topic / /fork run as
    #             independent sub-topic conversations replying in thread
    # - "thread": each topic / reply thread in a group gets its own independent agy conversation & replies in thread
    # - "chat": all messages in the same group share a single agy conversation
    group_session_scope: Literal["chat", "thread", "hybrid"] = "thread"
    # Default Feishu group/topic chat_id used when `/topic <title>` is invoked from a P2P chat
    # (empty = fallback to the most recently active group chat_id).
    default_topic_chat_id: str = ""
    # High-risk action types allowed to execute directly without approval cards.
    # Valid entries: "move_drive_file", "delete_drive_file", "replace_block", "delete_blocks",
    # "delete_sheet_tab", "delete_sheet_dimension", or "all"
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
    # Global per-member RBAC definitions (keyed by Feishu open_id)
    members: dict[str, MemberConfig] = Field(default_factory=dict)
    # Per-group context capture & RBAC policies (keyed by chat_id, optional "*" default)
    groups: dict[str, GroupPolicyConfig] = Field(default_factory=dict)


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
    # Route eligible unrestricted admin turns through the persistent `agy acp` stdio pool instead
    # of cold-spawning `agy -p` on every message; restricted / non-admin turns always use scoped `AgyRunner`.
    use_acp_for_turns: bool = True
    # Use a lean continuation prompt on subsequent turns of an existing conversation instead of
    # re-injecting the full static tool manual every turn (auto-refreshes on context change or compaction).
    compact_continuation_prompt: bool = True
    # Force a full prompt refresh after this many consecutive compact continuation turns.
    full_prompt_refresh_turns: int = Field(default=25, ge=1, le=500)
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

    def is_global_admin(self, open_id: str) -> bool:
        """Return True if `open_id` is listed in global `feishu.allowed_open_ids`."""
        return bool(open_id) and open_id in self.feishu.allowed_open_ids

    def _get_yaml_group_policy(self, chat_id: str) -> GroupPolicyConfig | None:
        wildcard = self.feishu.groups.get("*")
        specific = (
            self.feishu.groups.get(chat_id)
            if chat_id and chat_id != "*"
            else None
        )
        if wildcard is None and specific is None:
            return None
        if wildcard is not None and specific is None:
            return wildcard.model_copy(deep=True)
        if wildcard is None and specific is not None:
            return specific.model_copy(deep=True)

        assert wildcard is not None and specific is not None
        merged = wildcard.model_dump()
        for field_name in specific.model_fields_set:
            if field_name == "default_member_overrides":
                ov_updates = specific.default_member_overrides.model_dump(
                    include=specific.default_member_overrides.model_fields_set
                )
                merged["default_member_overrides"].update(ov_updates)
            elif field_name == "members":
                merged_members = dict(merged.get("members") or {})
                for oid, mcfg in specific.members.items():
                    merged_members[oid] = mcfg.model_dump()
                merged["members"] = merged_members
            else:
                merged[field_name] = specific.model_dump(include={field_name})[field_name]
        return GroupPolicyConfig.model_validate(merged)

    def get_group_policy(
        self,
        chat_id: str,
        runtime_override: dict[str, Any] | None = None,
    ) -> GroupPolicyConfig | None:
        """Resolve effective per-group policy by merging YAML (`*` + `chat_id`) and runtime overrides."""
        base = self._get_yaml_group_policy(chat_id)
        has_override = isinstance(runtime_override, dict) and bool(runtime_override)
        if base is None and not has_override:
            return None

        effective_base = base if base is not None else GroupPolicyConfig()
        if not has_override:
            return effective_base

        assert isinstance(runtime_override, dict)
        merged = effective_base.model_dump()

        for field_name in _GROUP_SCALAR_FIELDS:
            if field_name in runtime_override:
                val = runtime_override[field_name]
                if field_name == "session_scope" and isinstance(val, str):
                    normalized_ss = normalize_group_session_scope(val)
                    if normalized_ss is not None:
                        val = normalized_ss
                if val is not None or field_name == "require_mention":
                    merged[field_name] = val

        if isinstance(runtime_override.get("allowed_paths"), list):
            merged["allowed_paths"] = [str(x) for x in runtime_override["allowed_paths"]]

        if isinstance(runtime_override.get("default_member_overrides"), dict):
            dmo = dict(merged.get("default_member_overrides") or {})
            for k, v in runtime_override["default_member_overrides"].items():
                if k in MemberPermissionOverrides.model_fields:
                    dmo[k] = v
            merged["default_member_overrides"] = dmo

        # Admins list: supports direct replacement or additive/subtractive deltas
        if isinstance(runtime_override.get("admins"), list):
            admins = [str(x) for x in runtime_override["admins"]]
        else:
            admins = list(merged.get("admins") or [])
        if isinstance(runtime_override.get("admins_add"), list):
            admins.extend(str(x) for x in runtime_override["admins_add"])
        if isinstance(runtime_override.get("admins_remove"), list):
            remove_set = {str(x).strip() for x in runtime_override["admins_remove"]}
            admins = [x for x in admins if x.strip() not in remove_set]
        merged["admins"] = _dedupe_str_list(admins)

        # Blocked list: supports direct replacement or additive/subtractive deltas
        if isinstance(runtime_override.get("blocked_open_ids"), list):
            blocked = [str(x) for x in runtime_override["blocked_open_ids"]]
        else:
            blocked = list(merged.get("blocked_open_ids") or [])
        if isinstance(runtime_override.get("blocked_add"), list):
            blocked.extend(str(x) for x in runtime_override["blocked_add"])
        if isinstance(runtime_override.get("blocked_remove"), list):
            unblock_set = {str(x).strip() for x in runtime_override["blocked_remove"]}
            blocked = [x for x in blocked if x.strip() not in unblock_set]
        merged["blocked_open_ids"] = _dedupe_str_list(blocked)

        # Members map: per-open_id override; explicit None removes member entry
        if isinstance(runtime_override.get("members"), dict):
            merged_members = dict(merged.get("members") or {})
            for oid, raw_cfg in runtime_override["members"].items():
                clean_oid = str(oid or "").strip()
                if not clean_oid:
                    continue
                if raw_cfg is None:
                    merged_members.pop(clean_oid, None)
                    continue
                if isinstance(raw_cfg, MemberConfig):
                    cfg_dict = raw_cfg.model_dump(include=raw_cfg.model_fields_set)
                elif isinstance(raw_cfg, dict):
                    cfg_dict = {
                        k: v for k, v in raw_cfg.items() if k in MemberConfig.model_fields
                    }
                else:
                    continue

                if "role" in cfg_dict and cfg_dict["role"] is not None:
                    entry = dict(cfg_dict)
                    prev_name = str(
                        (merged_members.get(clean_oid) or {}).get("display_name") or ""
                    ).strip()
                    if not str(entry.get("display_name") or "").strip() and prev_name:
                        entry["display_name"] = prev_name
                    merged_members[clean_oid] = entry
                else:
                    entry = dict(merged_members.get(clean_oid) or {})
                    entry.update(cfg_dict)
                    merged_members[clean_oid] = entry
            merged["members"] = merged_members

        return GroupPolicyConfig.model_validate(merged)

    def resolve_member_permissions(
        self,
        open_id: str,
        *,
        chat_id: str = "",
        chat_type: str = "p2p",
        runtime_group_override: dict[str, Any] | None = None,
    ) -> EffectivePermissions | None:
        """Resolve effective RBAC permissions for `open_id`, or `None` if denied/blocked.

        Precedence:
          1. Group `blocked_open_ids` -> `None` (blocks even global admins if explicitly listed)
          2. Global admin (`open_id in feishu.allowed_open_ids`) -> `admin`
          3. Group `admins` -> `admin`
          4. Runtime per-group member override (`runtime_group_override["members"][open_id]`)
          5. YAML `groups[chat_id].members[open_id]` (or wildcard `"*"`)
          6. YAML `feishu.members[open_id]`
          7. Group `allow_all_members=True` -> `default_member_role` + `default_member_overrides`
          8. Otherwise -> `None`
        """
        clean_open_id = (open_id or "").strip()
        if not clean_open_id:
            return None

        global_member = self.feishu.members.get(clean_open_id)
        global_name = global_member.display_name.strip() if global_member is not None else ""

        if chat_type != "group":
            if self.is_global_admin(clean_open_id):
                return build_effective_permissions(
                    "admin",
                    display_name=global_name,
                    allowed_workspaces=[],
                )
            if global_member is not None:
                return build_effective_permissions(
                    global_member.role,
                    overrides=global_member,
                    display_name=global_name,
                    allowed_workspaces=list(global_member.allowed_workspaces),
                )
            return None

        policy = self.get_group_policy(chat_id, runtime_override=runtime_group_override)
        if policy is not None and not policy.enabled:
            return None
        if policy is not None and clean_open_id in policy.blocked_open_ids:
            return None

        # Inspect raw YAML vs runtime member entries to preserve exact layering semantics
        yaml_policy = self._get_yaml_group_policy(chat_id)
        yaml_group_member = (
            yaml_policy.members.get(clean_open_id) if yaml_policy is not None else None
        )
        # Preserve `model_fields_set` from the specific or wildcard YAML group config when present
        wildcard_yaml = self.feishu.groups.get("*")
        specific_yaml = (
            self.feishu.groups.get(chat_id)
            if chat_id and chat_id != "*"
            else None
        )
        specific_yaml_member = (
            specific_yaml.members.get(clean_open_id) if specific_yaml is not None else None
        )
        wildcard_yaml_member = (
            wildcard_yaml.members.get(clean_open_id) if wildcard_yaml is not None else None
        )
        source_yaml_member = (
            specific_yaml_member if specific_yaml_member is not None else wildcard_yaml_member
        )

        raw_rt_members = (
            runtime_group_override.get("members")
            if isinstance(runtime_group_override, dict)
            else None
        )
        rt_cleared = (
            isinstance(raw_rt_members, dict)
            and clean_open_id in raw_rt_members
            and raw_rt_members[clean_open_id] is None
        )
        rt_entry = (
            raw_rt_members[clean_open_id]
            if (
                isinstance(raw_rt_members, dict)
                and clean_open_id in raw_rt_members
                and isinstance(raw_rt_members[clean_open_id], (dict, MemberConfig))
            )
            else None
        )
        if rt_cleared:
            yaml_group_member = None
            source_yaml_member = None

        rt_name = ""
        if isinstance(rt_entry, MemberConfig):
            rt_name = rt_entry.display_name.strip()
        elif isinstance(rt_entry, dict):
            rt_name = str(rt_entry.get("display_name") or "").strip()
        grp_name = (
            yaml_group_member.display_name.strip() if yaml_group_member is not None else ""
        )
        resolved_name = rt_name or grp_name or global_name

        if self.is_global_admin(clean_open_id):
            return build_effective_permissions(
                "admin",
                display_name=resolved_name,
                allowed_workspaces=[],
            )

        if policy is not None and clean_open_id in policy.admins:
            return build_effective_permissions(
                "admin",
                display_name=resolved_name,
                allowed_workspaces=[],
            )

        # Compute base permissions from YAML group member > global member > allow_all_members
        base_perms: EffectivePermissions | None = None
        if yaml_group_member is not None:
            role_explicit = (
                "role" in source_yaml_member.model_fields_set
                if source_yaml_member is not None
                else True
            )
            if not role_explicit and global_member is not None:
                base_perms = build_effective_permissions(
                    global_member.role,
                    overrides=global_member,
                    display_name=resolved_name,
                    allowed_workspaces=list(global_member.allowed_workspaces),
                )
                assert source_yaml_member is not None
                base_perms = _apply_partial_overrides(
                    base_perms,
                    source_yaml_member,
                    display_name=resolved_name,
                )
            else:
                base_perms = build_effective_permissions(
                    yaml_group_member.role,
                    overrides=yaml_group_member,
                    display_name=resolved_name,
                    allowed_workspaces=list(yaml_group_member.allowed_workspaces),
                )
        elif global_member is not None:
            base_perms = build_effective_permissions(
                global_member.role,
                overrides=global_member,
                display_name=resolved_name,
                allowed_workspaces=list(global_member.allowed_workspaces),
            )
        elif policy is not None and policy.allow_all_members:
            base_perms = build_effective_permissions(
                policy.default_member_role,
                overrides=policy.default_member_overrides,
                display_name=resolved_name,
            )

        if rt_entry is None:
            return base_perms

        if isinstance(rt_entry, MemberConfig):
            rt_dict = rt_entry.model_dump(include=rt_entry.model_fields_set)
        else:
            rt_dict = {k: v for k, v in rt_entry.items() if k in MemberConfig.model_fields}

        if "role" in rt_dict and rt_dict["role"] is not None:
            rt_role: MemberRole = rt_dict["role"]
            ws = rt_dict.get("allowed_workspaces")
            return build_effective_permissions(
                rt_role,
                overrides=rt_dict,
                display_name=resolved_name,
                allowed_workspaces=list(ws) if isinstance(ws, list) else [],
            )

        if base_perms is None:
            default_role: MemberRole = (
                policy.default_member_role if policy is not None else "member"
            )
            default_ov = (
                policy.default_member_overrides
                if (policy is not None and policy.allow_all_members)
                else None
            )
            base_perms = build_effective_permissions(
                default_role,
                overrides=default_ov,
                display_name=resolved_name,
            )
        return _apply_partial_overrides(base_perms, rt_dict, display_name=resolved_name)

    def resolve_group_effective_file_access(
        self,
        *,
        chat_id: str,
        chat_type: str,
        permissions: EffectivePermissions | None,
        workspace_path: Path,
        runtime_group_override: dict[str, Any] | None = None,
    ) -> EffectiveFileAccess:
        """Resolve effective local-file and command access boundary for a turn.

        - P2P (`chat_type != "group"`): NEVER applies any group ceiling. Admins stay
          unrestricted; non-admins obey standard member RBAC scoped to `workspace_path`.
        - Group (`chat_type == "group"`): When the group sets `file_scope` to
          `"none"`, `"workspace_ro"`, or `"workspace_rw"` and either the requester is
          not an admin or `enforce_scope_for_admins=True`, enforces the fail-closed
          intersection of the group ceiling and member RBAC permissions.
        """
        ws_resolved = Path(workspace_path).expanduser().resolve()
        ws_str = str(ws_resolved)

        if chat_type != "group":
            if permissions is None or permissions.is_admin:
                can_files = True if permissions is None else bool(permissions.can_use_local_files)
                can_cmds = True if permissions is None else bool(permissions.can_run_commands)
                return EffectiveFileAccess(
                    scope="unrestricted",
                    allowed_dirs=[ws_str],
                    primary_workspace=ws_str,
                    can_read_files=can_files,
                    can_write_files=can_files,
                    can_run_commands=can_cmds,
                    restrict_to_allowed_dirs=False,
                    is_group_turn=False,
                    enforced_by_group=False,
                )
            can_files = bool(permissions.can_use_local_files)
            can_cmds = bool(permissions.can_run_commands)
            return EffectiveFileAccess(
                scope="workspace_rw" if can_files else "none",
                allowed_dirs=[ws_str],
                primary_workspace=ws_str,
                can_read_files=can_files,
                can_write_files=can_files,
                can_run_commands=can_cmds,
                restrict_to_allowed_dirs=True,
                is_group_turn=False,
                enforced_by_group=False,
            )

        base_chat_id = (chat_id or "").strip().split("::thread::", 1)[0].strip()
        policy = self.get_group_policy(base_chat_id, runtime_override=runtime_group_override)

        if policy is not None and policy.allowed_paths:
            candidate_dirs = validate_group_allowed_paths(
                list(policy.allowed_paths),
                require_existing=False,
            )
            allowed_dirs = candidate_dirs if candidate_dirs else [ws_str]
        else:
            allowed_dirs = [ws_str]

        if any(ws_resolved.is_relative_to(Path(d)) for d in allowed_dirs):
            primary_workspace = ws_str
        else:
            primary_workspace = allowed_dirs[0]

        raw_scope = policy.file_scope if policy is not None else ""
        ceiling_applies = (
            policy is not None
            and raw_scope in ("none", "workspace_ro", "workspace_rw")
            and (
                permissions is None
                or not permissions.is_admin
                or policy.enforce_scope_for_admins
            )
        )

        if ceiling_applies:
            if raw_scope == "none":
                return EffectiveFileAccess(
                    scope="none",
                    allowed_dirs=allowed_dirs,
                    primary_workspace=primary_workspace,
                    can_read_files=False,
                    can_write_files=False,
                    can_run_commands=False,
                    restrict_to_allowed_dirs=True,
                    is_group_turn=True,
                    enforced_by_group=True,
                )
            if raw_scope == "workspace_ro":
                can_read = bool(
                    permissions and (permissions.is_admin or permissions.can_use_local_files)
                )
                return EffectiveFileAccess(
                    scope="workspace_ro",
                    allowed_dirs=allowed_dirs,
                    primary_workspace=primary_workspace,
                    can_read_files=can_read,
                    can_write_files=False,
                    can_run_commands=False,
                    restrict_to_allowed_dirs=True,
                    is_group_turn=True,
                    enforced_by_group=True,
                )
            # raw_scope == "workspace_rw"
            can_read = bool(
                permissions and (permissions.is_admin or permissions.can_use_local_files)
            )
            can_cmd = bool(
                permissions and (permissions.is_admin or permissions.can_run_commands)
            )
            return EffectiveFileAccess(
                scope="workspace_rw",
                allowed_dirs=allowed_dirs,
                primary_workspace=primary_workspace,
                can_read_files=can_read,
                can_write_files=can_read,
                can_run_commands=can_cmd,
                restrict_to_allowed_dirs=True,
                is_group_turn=True,
                enforced_by_group=True,
            )

        # Standard existing RBAC behavior when group ceiling does not apply
        if permissions is None or permissions.is_admin:
            can_files = True if permissions is None else bool(permissions.can_use_local_files)
            can_cmds = True if permissions is None else bool(permissions.can_run_commands)
            return EffectiveFileAccess(
                scope="unrestricted",
                allowed_dirs=[ws_str],
                primary_workspace=ws_str,
                can_read_files=can_files,
                can_write_files=can_files,
                can_run_commands=can_cmds,
                restrict_to_allowed_dirs=False,
                is_group_turn=True,
                enforced_by_group=False,
            )

        can_files = bool(permissions.can_use_local_files)
        can_cmds = bool(permissions.can_run_commands)
        return EffectiveFileAccess(
            scope="workspace_rw" if can_files else "none",
            allowed_dirs=[ws_str],
            primary_workspace=ws_str,
            can_read_files=can_files,
            can_write_files=can_files,
            can_run_commands=can_cmds,
            restrict_to_allowed_dirs=True,
            is_group_turn=True,
            enforced_by_group=False,
        )

    def is_chat_allowed(
        self,
        chat_id: str,
        chat_type: str,
        *,
        runtime_group_override: dict[str, Any] | None = None,
    ) -> bool:
        if chat_type == "group" and not self.feishu.allow_group_at:
            return False
        if chat_type == "group":
            policy = self.get_group_policy(chat_id, runtime_override=runtime_group_override)
            if policy is not None and not policy.enabled:
                return False
            explicit_group = bool(chat_id and chat_id != "*" and chat_id in self.feishu.groups)
            if explicit_group and policy is not None and policy.enabled:
                return True
            if self.feishu.allowed_chat_ids:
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
