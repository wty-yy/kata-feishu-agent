"""Runtime inspection for `agy` models, quota usage, default settings, and conversation context."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from feishu_agent.agy.runner import build_sanitized_env
from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAgentError
from feishu_agent.models import ChatSession

logger = logging.getLogger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_MODEL_LINE_SPLIT_RE = re.compile(r"\s{2,}")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_DELIM_USER_RE = re.compile(
    r"<<<BEGIN_USER_REQUEST>>>\s*(.*?)\s*<<<END_USER_REQUEST>>>",
    re.DOTALL,
)
_AGY_PROFILE_BIN_RE = re.compile(r"^agy([2-9]|[1-9][0-9]+)$")

MODELS_CACHE_TTL_SECONDS = 300.0
DEFAULT_ACCOUNT_SETTING_KEY = "default_agy_account"
DEFAULT_ACCOUNT_LABELS_PATH = Path("~/.config/antigravity/account-labels.env")


class AgyAccountInfo(BaseModel):
    """A locally available `agy` account/profile binary (e.g., `agy`, `agy2`, `agy3`)."""

    name: str
    binary: str
    label: str = ""
    aliases: list[str] = Field(default_factory=list)
    is_config_default: bool = False

    @property
    def compact_label(self) -> str:
        if self.label:
            return f"{self.name} ({self.label})"
        return self.name

    @property
    def markdown_label(self) -> str:
        if self.label:
            return f"`{self.name}` (`{self.label}`)"
        return f"`{self.name}`"


class EffectiveAccountInfo(BaseModel):
    """Resolved `agy` account active for a chat session (with source attribution)."""

    name: str = "agy"
    binary: str = "agy"
    label: str = ""
    source: str = "config.yaml 全局默认"

    @property
    def compact_label(self) -> str:
        if self.label:
            return f"{self.name} ({self.label})"
        return self.name

    @property
    def markdown_label(self) -> str:
        if self.label:
            return f"`{self.name}` (`{self.label}`)"
        return f"`{self.name}`"


class AvailableModel(BaseModel):
    """A single model entry returned by `agy models`."""

    id: str
    display_name: str


class EffectiveModelInfo(BaseModel):
    """Resolved model actually active for a chat session (with source attribution)."""

    model_id: str = ""
    display_name: str = ""
    source: str = "CLI 默认配置"
    last_turn_model: str | None = None

    @property
    def label(self) -> str:
        if self.display_name and self.model_id and self.display_name.lower() != self.model_id.lower():
            return f"{self.display_name} (`{self.model_id}`)"
        if self.display_name:
            return f"`{self.display_name}`"
        if self.model_id:
            return f"`{self.model_id}`"
        return "`(未指定 / CLI 自动选择)`"

    @property
    def compact_name(self) -> str:
        return self.display_name or self.model_id or ""


class UsageBucket(BaseModel):
    """One quota window bucket (e.g. weekly or 5-hour remaining)."""

    id: str = ""
    name: str
    window: str = ""
    remaining_fraction: float = 1.0
    remaining_percent: int = 100
    reset_time_iso: str = ""
    reset_time_local: str = ""
    description: str = ""


class UsageGroup(BaseModel):
    """Model quota group (e.g. Gemini Models, Claude and GPT models)."""

    name: str
    description: str = ""
    buckets: list[UsageBucket] = Field(default_factory=list)


class UsageReport(BaseModel):
    """Structured account quota usage report parsed from `agy usage --json`."""

    groups: list[UsageGroup] = Field(default_factory=list)
    description: str = ""
    raw_text: str = ""
    fetched_at: str = ""
    account_name: str = ""
    account_label: str = ""

    @property
    def account_compact_label(self) -> str:
        if self.account_name and self.account_label:
            return f"{self.account_name} ({self.account_label})"
        return self.account_name


class AccountUsageEntry(BaseModel):
    """Usage query outcome for a single discovered `agy` account in `/usage all`."""

    account: AgyAccountInfo
    report: UsageReport | None = None
    error: str = ""


class ContextSnapshot(BaseModel):
    """Complete context and token telemetry snapshot for a Feishu session or local conversation."""

    chat_id: str = ""
    conversation_id: str | None = None
    short_id: str = ""
    title: str = ""
    source: Literal["agy", "antigravity-app", "new"] = "new"
    workspace_name: str = ""
    workspace_path: str = ""
    workspace_uris: list[str] = Field(default_factory=list)
    doc_alias: str = ""
    doc_target: str = ""

    effective_account: EffectiveAccountInfo = Field(default_factory=EffectiveAccountInfo)
    effective_model: EffectiveModelInfo = Field(default_factory=EffectiveModelInfo)
    context_window_tokens: int | None = None

    has_transcript: bool = False
    transcript_size_bytes: int = 0
    created_at: str = ""
    last_active_at: str = ""

    # Latest turn context window occupancy
    last_input_tokens: int = 0
    last_cache_read_tokens: int = 0
    last_context_tokens: int = 0
    last_output_tokens: int = 0
    cache_hit_rate: float | None = None
    window_usage_percent: float | None = None

    # Cumulative across entire conversation transcript
    total_input_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_output_tokens: int = 0

    # Activity & compaction stats
    total_steps: int = 0
    user_turns: int = 0
    assistant_steps: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    system_messages: int = 0
    compaction_count: int = 0
    last_compaction_at: str = ""
    last_compaction_tokens: int = 0
    last_compaction_summary_tokens: int = 0
    compacted_since_last_turn: bool = False

    # Runtime policy flags
    sandbox: bool = True
    mode: str = "auto"
    dangerously_skip_permissions: bool = False
    allow_all_local_files: bool = False
    effort: str = ""
    timeout_seconds: int = 1200
    mcp_server_name: str = "feishu-docs"
    auto_approve_summary: str = ""
    send_image_dirs_count: int = 0
    pending_count: int = 0
    active_running: bool = False


def format_token_count(count: int) -> str:
    """Human-readable token formatting (e.g. 266.4K, 1.0M, 850)."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def format_iso_local(ts: str) -> str:
    """Convert an ISO-8601 UTC timestamp to local wall-clock time string."""
    raw = (ts or "").strip()
    if not raw:
        return ""
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        tz_label = local_dt.tzname() or ""
        return f"{local_dt.strftime('%Y-%m-%d %H:%M')} {tz_label}".strip()
    except ValueError:
        return raw


def render_progress_bar(percent: float, *, width: int = 10) -> str:
    """Render a clean unicode progress bar (e.g. `██████░░░░`)."""
    clamped = max(0.0, min(100.0, percent))
    filled = round((clamped / 100.0) * width)
    return "█" * filled + "░" * (width - filled)


def estimate_context_window(model_name: str) -> int | None:
    """Return reference context window size (in tokens) for known model families."""
    lowered = (model_name or "").strip().lower()
    if not lowered:
        return None
    if any(k in lowered for k in ("gemini", "orchestrator", "neon", "carbon", "hydrogen", "argon")):
        return 1_000_000
    if "claude" in lowered or "opus" in lowered or "sonnet" in lowered:
        return 200_000
    if "gpt-5" in lowered or "gpt-4.1" in lowered:
        return 1_000_000
    if "gpt-4" in lowered:
        return 128_000
    return None


def _clean_terminal_line(raw_line: str) -> str:
    # Keep text after last carriage return (strips spinner frames like `⠋ Fetching...\r`)
    segment = raw_line.split("\r")[-1]
    return _ANSI_ESCAPE_RE.sub("", segment).strip()


def parse_agy_models_output(stdout: str) -> list[AvailableModel]:
    """Parse `agy models` stdout into structured AvailableModel rows."""
    models: list[AvailableModel] = []
    seen: set[str] = set()
    for raw_line in (stdout or "").splitlines():
        line = _clean_terminal_line(raw_line)
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith(("usage:", "flags:", "fetching ", "available models")):
            continue
        parts = _MODEL_LINE_SPLIT_RE.split(line, maxsplit=1)
        if len(parts) == 2:
            model_id, display = parts[0].strip(), parts[1].strip()
        else:
            tokens = line.split(None, 1)
            if not tokens:
                continue
            model_id = tokens[0].strip()
            display = tokens[1].strip() if len(tokens) > 1 else model_id
        if not model_id or not re.match(r"^[A-Za-z0-9._:/-]+$", model_id):
            continue
        if model_id in seen:
            continue
        seen.add(model_id)
        models.append(AvailableModel(id=model_id, display_name=display or model_id))
    return models


def parse_agy_usage_json(stdout: str) -> UsageReport:
    """Parse `agy usage --json` stdout into a structured UsageReport."""
    cleaned_lines = [_clean_terminal_line(ln) for ln in (stdout or "").splitlines()]
    joined = "\n".join(ln for ln in cleaned_lines if ln)
    start = joined.find("{")
    if start < 0:
        raise FeishuAgentError("`agy usage --json` did not return a JSON object.")

    try:
        payload = json.loads(joined[start:])
    except json.JSONDecodeError as exc:
        raise FeishuAgentError(f"Failed to parse `agy usage --json` output: {exc}") from exc

    if not isinstance(payload, dict):
        raise FeishuAgentError("Unexpected JSON payload from `agy usage --json`.")

    status = str(payload.get("status") or "").upper()
    if status and status not in ("SUCCESS", "OK"):
        err_msg = str(payload.get("error") or payload.get("response") or status)
        raise FeishuAgentError(f"`agy usage` failed: {err_msg}")

    raw_text = str(payload.get("response") or "").strip()
    cmd_data = (
        payload.get("command", {}).get("data", {})
        if isinstance(payload.get("command"), dict)
        else {}
    )
    if not isinstance(cmd_data, dict):
        cmd_data = {}

    groups: list[UsageGroup] = []
    raw_groups = cmd_data.get("groups")
    if isinstance(raw_groups, list):
        for grp in raw_groups:
            if not isinstance(grp, dict):
                continue
            buckets: list[UsageBucket] = []
            for raw_b in grp.get("buckets") or []:
                if not isinstance(raw_b, dict):
                    continue
                frac_raw = raw_b.get("remaining_fraction")
                try:
                    frac = float(frac_raw) if frac_raw is not None else 1.0
                except (TypeError, ValueError):
                    frac = 1.0
                frac = max(0.0, min(1.0, frac))
                reset_iso = str(raw_b.get("reset_time") or "").strip()
                buckets.append(
                    UsageBucket(
                        id=str(raw_b.get("id") or ""),
                        name=str(raw_b.get("name") or raw_b.get("window") or "Quota"),
                        window=str(raw_b.get("window") or ""),
                        remaining_fraction=frac,
                        remaining_percent=round(frac * 100),
                        reset_time_iso=reset_iso,
                        reset_time_local=format_iso_local(reset_iso),
                        description=str(raw_b.get("description") or "").strip(),
                    )
                )
            groups.append(
                UsageGroup(
                    name=str(grp.get("name") or "Models"),
                    description=str(grp.get("description") or "").strip(),
                    buckets=buckets,
                )
            )

    # Fallback: parse tab-separated `response` if `command.data.groups` was absent
    if not groups and raw_text:
        by_group: dict[str, list[UsageBucket]] = {}
        for line in raw_text.splitlines():
            cols = [c.strip() for c in line.split("\t")]
            if len(cols) < 3:
                continue
            grp_name, bucket_name, pct_str = cols[0], cols[1], cols[2]
            reset_iso = cols[3] if len(cols) > 3 else ""
            pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", pct_str)
            pct = float(pct_match.group(1)) if pct_match else 0.0
            by_group.setdefault(grp_name, []).append(
                UsageBucket(
                    name=bucket_name,
                    remaining_fraction=max(0.0, min(1.0, pct / 100.0)),
                    remaining_percent=round(pct),
                    reset_time_iso=reset_iso,
                    reset_time_local=format_iso_local(reset_iso),
                )
            )
        for grp_name, buckets in by_group.items():
            groups.append(UsageGroup(name=grp_name, buckets=buckets))

    return UsageReport(
        groups=groups,
        description=str(cmd_data.get("description") or "").strip(),
        raw_text=raw_text,
        fetched_at=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z").strip(),
    )


_MODEL_TIER_RE = re.compile(r"^(.*?)\s*\(([^()]+)\)\s*$")
_TIER_PRIORITY: dict[str, int] = {
    "max": 0,
    "xhigh": 1,
    "extra high": 1,
    "high": 2,
    "medium": 3,
    "med": 3,
    "low": 4,
    "minimal": 5,
    "min": 5,
    "none": 6,
    "neon": 10,
    "carbon": 11,
    "hydrogen": 12,
    "argon": 13,
}


def split_model_family_and_tier(model: AvailableModel) -> tuple[str, str]:
    """Split a model's display name into `(family_name, tier_label)`."""
    display = (model.display_name or model.id).strip()
    match = _MODEL_TIER_RE.match(display)
    if match:
        family = match.group(1).strip() or display
        tier = match.group(2).strip() or "默认"
        return family, tier
    return display, "默认"


def _tier_sort_key(tier_label: str, original_index: int) -> tuple[int, int]:
    rank = _TIER_PRIORITY.get(tier_label.strip().lower(), 50)
    return (rank, original_index)


def group_and_sort_models(
    models: list[AvailableModel],
) -> list[tuple[str, list[tuple[str, AvailableModel]]]]:
    """Group models by family (preserving family order) and sort tiers from high to low."""
    family_order: list[str] = []
    buckets: dict[str, list[tuple[int, str, AvailableModel]]] = {}
    for idx, model in enumerate(models):
        family, tier = split_model_family_and_tier(model)
        if family not in buckets:
            family_order.append(family)
            buckets[family] = []
        buckets[family].append((idx, tier, model))

    grouped: list[tuple[str, list[tuple[str, AvailableModel]]]] = []
    for family in family_order:
        entries = buckets[family]
        entries.sort(key=lambda item: _tier_sort_key(item[1], item[0]))
        grouped.append((family, [(tier, m) for _, tier, m in entries]))
    return grouped


def flatten_sorted_models(models: list[AvailableModel]) -> list[AvailableModel]:
    """Return models flattened in the exact display order produced by `group_and_sort_models`."""
    return [m for _, items in group_and_sort_models(models) for _, m in items]


def _match_model_in_catalog(
    query: str,
    models: list[AvailableModel],
) -> AvailableModel | None:
    cleaned = (query or "").strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    for m in models:
        if m.id.lower() == low or m.display_name.lower() == low:
            return m
    # Normalized match ignoring spaces/hyphens/parentheses
    norm_q = re.sub(r"[\s_()/-]+", "", low)
    for m in models:
        if (
            re.sub(r"[\s_()/-]+", "", m.id.lower()) == norm_q
            or re.sub(r"[\s_()/-]+", "", m.display_name.lower()) == norm_q
        ):
            return m
    return None


def _extract_title_from_user_content(raw_content: str) -> str:
    text = (raw_content or "").strip()
    m_delim = _DELIM_USER_RE.search(text)
    if m_delim:
        text = m_delim.group(1).strip()
    else:
        m_req = _USER_REQUEST_RE.search(text)
        if m_req:
            text = m_req.group(1).strip()
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if len(first) > 64:
        return first[:64].rstrip() + "…"
    return first


def read_account_labels(labels_path: Path | None = None) -> dict[str, str]:
    """Read optional `agy1=...`, `agy2=...` labels from `switch-agy`'s `account-labels.env`."""
    path = (labels_path if labels_path is not None else DEFAULT_ACCOUNT_LABELS_PATH).expanduser()
    if not path.is_file():
        return {}
    labels: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key and val:
                labels[key] = val
    except OSError:
        return {}
    return labels


def _account_sort_key(account: AgyAccountInfo) -> tuple[int, int, str]:
    low = account.name.lower()
    if low == "agy":
        return (0, 1, low)
    match = _AGY_PROFILE_BIN_RE.match(low)
    if match:
        return (0, int(match.group(1)), low)
    return (1, 0, low)


def _aliases_for_account_name(name: str) -> list[str]:
    low = name.lower()
    if low == "agy":
        return ["agy1", "1"]
    match = _AGY_PROFILE_BIN_RE.match(low)
    if match:
        return [match.group(1)]
    return []


def _label_for_account_name(name: str, labels: dict[str, str]) -> str:
    if name in labels:
        return labels[name]
    low = name.lower()
    if low == "agy":
        return labels.get("agy") or labels.get("agy1") or ""
    return labels.get(low, "")


class AgyRuntimeInfoService:
    """Provides live `agy` account discovery, `agy models`, `agy usage`, default settings, and context metrics."""

    def __init__(
        self,
        settings: Settings,
        *,
        cache_ttl_seconds: float = MODELS_CACHE_TTL_SECONDS,
        account_labels_path: Path | None = None,
        profile_bin_dirs: list[Path] | None = None,
    ) -> None:
        self.settings = settings
        self._cache_ttl = cache_ttl_seconds
        self._account_labels_path = account_labels_path
        self._profile_bin_dirs = profile_bin_dirs
        self._lock = threading.Lock()
        self._models_cache: list[AvailableModel] = []
        self._models_cached_at: float = 0.0
        self._models_cache_by_binary: dict[str, tuple[float, list[AvailableModel]]] = {}

    def _profile_search_dirs(self) -> list[Path]:
        if self._profile_bin_dirs is not None:
            return [Path(d).expanduser() for d in self._profile_bin_dirs]
        dirs: list[Path] = []
        seen: set[str] = set()

        def _add(p: Path) -> None:
            try:
                resolved = str(p.expanduser().resolve())
            except OSError:
                resolved = str(p.expanduser())
            if resolved not in seen and p.expanduser().is_dir():
                seen.add(resolved)
                dirs.append(p.expanduser())

        resolved_bin = shutil.which(self.settings.agy.binary)
        if resolved_bin:
            _add(Path(resolved_bin).parent)
        elif "/" in self.settings.agy.binary:
            _add(Path(self.settings.agy.binary).expanduser().parent)

        _add(Path("~/.local/bin"))
        return dirs

    def list_accounts(self) -> list[AgyAccountInfo]:
        """Discover configured and local `switch-agy` accounts (`agy`, `agy2`, `agy3`, ...)."""
        labels = read_account_labels(self._account_labels_path)
        config_binary = self.settings.agy.binary.strip() or "agy"
        config_name = Path(config_binary).name or "agy"

        accounts_by_name: dict[str, AgyAccountInfo] = {
            config_name: AgyAccountInfo(
                name=config_name,
                binary=config_binary,
                label=_label_for_account_name(config_name, labels),
                aliases=_aliases_for_account_name(config_name),
                is_config_default=True,
            )
        }

        # Explicit accounts from config.yaml (`agy.accounts`)
        for raw_name, raw_bin in self.settings.agy.accounts.items():
            name = (raw_name or "").strip()
            binary = (raw_bin or "").strip()
            if not name or not binary:
                continue
            is_cfg_default = name == config_name or binary == config_binary
            accounts_by_name[name] = AgyAccountInfo(
                name=name,
                binary=binary,
                label=_label_for_account_name(name, labels),
                aliases=_aliases_for_account_name(name),
                is_config_default=is_cfg_default,
            )

        # Auto-discover sibling `agy`, `agy2`, `agy3`, ... binaries in local bin directories
        for bin_dir in self._profile_search_dirs():
            try:
                entries = list(bin_dir.iterdir())
            except OSError:
                continue
            for entry in entries:
                fname = entry.name
                if fname != "agy" and not _AGY_PROFILE_BIN_RE.match(fname):
                    continue
                if fname in accounts_by_name:
                    continue
                try:
                    if not entry.is_file() or not os.access(entry, os.X_OK):
                        continue
                except OSError:
                    continue
                which_hit = shutil.which(fname)
                use_binary = (
                    fname
                    if which_hit and Path(which_hit).resolve() == entry.resolve()
                    else str(entry)
                )
                accounts_by_name[fname] = AgyAccountInfo(
                    name=fname,
                    binary=use_binary,
                    label=_label_for_account_name(fname, labels),
                    aliases=_aliases_for_account_name(fname),
                    is_config_default=(fname == config_name),
                )

        ordered = sorted(accounts_by_name.values(), key=_account_sort_key)
        return ordered

    def _find_account_in_list(
        self,
        query: str,
        accounts: list[AgyAccountInfo],
    ) -> AgyAccountInfo | None:
        cleaned = (query or "").strip()
        if not cleaned:
            return None
        low = cleaned.lower()
        for acct in accounts:
            if acct.name.lower() == low:
                return acct
        for acct in accounts:
            if any(alias.lower() == low for alias in acct.aliases):
                return acct
        for acct in accounts:
            if acct.label and acct.label.lower() == low:
                return acct
        if cleaned.isdigit():
            idx = int(cleaned)
            if 1 <= idx <= len(accounts):
                return accounts[idx - 1]
        return None

    def resolve_account_choice(self, query: str) -> AgyAccountInfo:
        """Resolve a user account query (`agy`, `agy1`, `agy2`, `2`, label, or 1-based index)."""
        accounts = self.list_accounts()
        found = self._find_account_in_list(query, accounts)
        if found is not None:
            return found
        available = ", ".join(acct.markdown_label for acct in accounts) or "`agy`"
        raise FeishuAgentError(
            f"未找到名为 `{query}` 的可用 `agy` 账号。\n\n本机可用账号：{available}"
        )

    def resolve_effective_account(
        self,
        session: ChatSession | None = None,
        *,
        global_default_override: str | None = None,
    ) -> EffectiveAccountInfo:
        """Resolve the real `agy` account active for `session` with source attribution."""
        accounts = self.list_accounts()

        if session is not None and session.account_override and session.account_override.strip():
            matched = self._find_account_in_list(session.account_override, accounts)
            if matched is not None:
                return EffectiveAccountInfo(
                    name=matched.name,
                    binary=matched.binary,
                    label=matched.label,
                    source="当前会话覆盖",
                )
            logger.warning(
                "Session %s account_override '%s' not found in discovered accounts; falling back",
                session.chat_id,
                session.account_override,
            )

        if global_default_override and global_default_override.strip():
            matched = self._find_account_in_list(global_default_override, accounts)
            if matched is not None:
                return EffectiveAccountInfo(
                    name=matched.name,
                    binary=matched.binary,
                    label=matched.label,
                    source="运行时全局默认",
                )
            logger.warning(
                "Global default account override '%s' not found in discovered accounts; falling back",
                global_default_override,
            )

        config_default = next((a for a in accounts if a.is_config_default), None)
        if config_default is not None:
            return EffectiveAccountInfo(
                name=config_default.name,
                binary=config_default.binary,
                label=config_default.label,
                source="config.yaml 全局默认",
            )

        fallback_bin = self.settings.agy.binary.strip() or "agy"
        return EffectiveAccountInfo(
            name=Path(fallback_bin).name or "agy",
            binary=fallback_bin,
            label="",
            source="config.yaml 全局默认",
        )

    def _run_agy(
        self,
        args: list[str],
        *,
        timeout: float = 20.0,
        binary: str | None = None,
    ) -> str:
        effective_binary = (binary or self.settings.agy.binary).strip() or self.settings.agy.binary
        cmd = [effective_binary, *args]
        env = build_sanitized_env(os.environ, self.settings.agy.strip_env_prefixes)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except OSError as exc:
            raise FeishuAgentError(f"无法执行 `{effective_binary}`：{exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise FeishuAgentError(f"`{' '.join(cmd)}` 执行超时（>{timeout:.0f}s）。") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise FeishuAgentError(f"`{' '.join(cmd)}` 返回错误：{err[:600]}")
        return proc.stdout or ""

    def get_cached_models(self, *, binary: str | None = None) -> list[AvailableModel]:
        with self._lock:
            if binary:
                cached = self._models_cache_by_binary.get(binary)
                if cached is not None:
                    return list(cached[1])
            return list(self._models_cache)

    def list_models(self, *, force_refresh: bool = False) -> list[AvailableModel]:
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._models_cache
                and (now - self._models_cached_at) < self._cache_ttl
            ):
                return list(self._models_cache)

        stdout = self._run_agy(["models"], timeout=20.0)
        parsed = parse_agy_models_output(stdout)
        if parsed:
            with self._lock:
                self._models_cache = parsed
                self._models_cached_at = time.monotonic()
                self._models_cache_by_binary[self.settings.agy.binary] = (
                    self._models_cached_at,
                    parsed,
                )
        return parsed

    def list_models_for_account(
        self,
        *,
        force_refresh: bool = False,
        binary: str | None = None,
    ) -> list[AvailableModel]:
        """List available models for a specific account binary while keeping default `list_models()` override-safe."""
        effective_binary = (binary or self.settings.agy.binary).strip() or self.settings.agy.binary
        if effective_binary == self.settings.agy.binary:
            return self.list_models(force_refresh=force_refresh)

        now = time.monotonic()
        with self._lock:
            cached = self._models_cache_by_binary.get(effective_binary)
            if cached is not None and not force_refresh and (now - cached[0]) < self._cache_ttl:
                return list(cached[1])

        stdout = self._run_agy(["models"], timeout=20.0, binary=effective_binary)
        parsed = parse_agy_models_output(stdout)
        if parsed:
            with self._lock:
                self._models_cache_by_binary[effective_binary] = (time.monotonic(), parsed)
        return parsed

    def get_usage(self) -> UsageReport:
        stdout = self._run_agy(["usage", "--json"], timeout=25.0)
        report = parse_agy_usage_json(stdout)
        default_acct = self.resolve_effective_account()
        return report.model_copy(
            update={
                "account_name": default_acct.name,
                "account_label": default_acct.label,
            }
        )

    def get_usage_for_account(
        self,
        account: AgyAccountInfo | EffectiveAccountInfo,
    ) -> UsageReport:
        """Query quota usage for a specific `agy` account (preserving `get_usage()` test overrides)."""
        if account.binary == self.settings.agy.binary:
            report = self.get_usage()
        else:
            stdout = self._run_agy(["usage", "--json"], timeout=25.0, binary=account.binary)
            report = parse_agy_usage_json(stdout)
        return report.model_copy(
            update={
                "account_name": account.name,
                "account_label": account.label,
            }
        )

    def get_all_usage(self) -> list[AccountUsageEntry]:
        """Query quota usage across all discovered `agy` accounts in parallel."""
        accounts = self.list_accounts()
        if not accounts:
            return []

        def _query_one(acct: AgyAccountInfo) -> AccountUsageEntry:
            try:
                report = self.get_usage_for_account(acct)
                return AccountUsageEntry(account=acct, report=report)
            except FeishuAgentError as exc:
                return AccountUsageEntry(account=acct, error=str(exc))

        if len(accounts) == 1:
            return [_query_one(accounts[0])]

        max_workers = min(4, len(accounts))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_query_one, acct) for acct in accounts]
            return [fut.result() for fut in futures]

    def read_cli_default_model(self, *, account_name: str | None = None) -> str | None:
        """Read default `model` from the local `agy` CLI `settings.json` (zero network I/O)."""
        candidate_paths: list[Path] = []
        if (
            account_name
            and _AGY_PROFILE_BIN_RE.match(account_name)
            and self._profile_bin_dirs is None
        ):
            candidate_paths.append(
                Path.home() / f".{account_name}-home" / ".gemini" / "antigravity-cli" / "settings.json"
            )
        for raw_dir in self.settings.conversations.app_data_dirs:
            cleaned = (raw_dir or "").strip()
            if cleaned:
                candidate_paths.append(Path(cleaned).expanduser() / "settings.json")

        for settings_path in candidate_paths:
            if not settings_path.is_file():
                continue
            try:
                data = json.loads(settings_path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                val = data.get("model")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    def _find_conversation_files(
        self,
        conversation_id: str,
    ) -> tuple[Path | None, dict[str, Any] | None, Literal["agy", "antigravity-app"]]:
        if not conversation_id or not _UUID_RE.match(conversation_id):
            return None, None, "agy"

        found_transcript: Path | None = None
        found_meta: dict[str, Any] | None = None
        found_source: Literal["agy", "antigravity-app"] = "agy"

        for raw_dir in self.settings.conversations.app_data_dirs:
            cleaned = (raw_dir or "").strip()
            if not cleaned:
                continue
            base = Path(cleaned).expanduser().resolve()
            source: Literal["agy", "antigravity-app"] = (
                "agy" if "cli" in base.name.lower() else "antigravity-app"
            )
            if found_transcript is None:
                candidate = (
                    base / "brain" / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
                )
                if candidate.is_file():
                    found_transcript = candidate
                    found_source = source
            if found_meta is None:
                meta_path = base / "cache" / "conversation_metadata.json"
                if meta_path.is_file():
                    try:
                        payload = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
                        convs = payload.get("conversations") if isinstance(payload, dict) else None
                        if isinstance(convs, dict) and conversation_id in convs:
                            entry = convs[conversation_id]
                            if isinstance(entry, dict):
                                found_meta = entry
                    except (OSError, json.JSONDecodeError):
                        pass

        return found_transcript, found_meta, found_source

    def resolve_effective_model(
        self,
        session: ChatSession,
        *,
        transcript_model: str | None = None,
        models: list[AvailableModel] | None = None,
        account_name: str | None = None,
    ) -> EffectiveModelInfo:
        """Resolve the real model active for `session` (never hiding behind a generic 'CLI default')."""
        catalog = models if models is not None else self.get_cached_models()
        cli_default = self.read_cli_default_model(account_name=account_name)

        def _build(raw_value: str, source: str) -> EffectiveModelInfo:
            matched = _match_model_in_catalog(raw_value, catalog)
            if matched is not None:
                return EffectiveModelInfo(
                    model_id=matched.id,
                    display_name=matched.display_name,
                    source=source,
                    last_turn_model=transcript_model,
                )
            # If raw_value looks like a display name and transcript_model matches it loosely, combine them
            if (
                transcript_model
                and " " in raw_value
                and re.sub(r"[\s_()/-]+", "", raw_value.lower())
                == re.sub(r"[\s_()/-]+", "", transcript_model.lower())
            ):
                return EffectiveModelInfo(
                    model_id=transcript_model,
                    display_name=raw_value,
                    source=source,
                    last_turn_model=transcript_model,
                )
            if " " in raw_value:
                return EffectiveModelInfo(
                    model_id="",
                    display_name=raw_value,
                    source=source,
                    last_turn_model=transcript_model,
                )
            return EffectiveModelInfo(
                model_id=raw_value,
                display_name="",
                source=source,
                last_turn_model=transcript_model,
            )

        if session.model_override and session.model_override.strip():
            return _build(session.model_override.strip(), "当前会话覆盖")

        if self.settings.agy.model and self.settings.agy.model.strip():
            return _build(self.settings.agy.model.strip(), "config.yaml 全局默认")

        if cli_default:
            return _build(cli_default, "agy CLI 全局默认")

        if transcript_model:
            return _build(transcript_model, "当前会话最近一轮")

        return EffectiveModelInfo(
            model_id="",
            display_name="",
            source="CLI 自动选择",
            last_turn_model=None,
        )

    def resolve_model_choice(
        self,
        raw_input: str,
        *,
        models: list[AvailableModel] | None = None,
    ) -> tuple[str, str | None]:
        """Resolve a user `/model <arg>` selection (1-based index, model ID, or display name).

        Returns `(canonical_model_id, display_name_or_none)`.
        """
        cleaned = (raw_input or "").strip()
        catalog = models if models is not None else self.get_cached_models()

        if cleaned.isdigit():
            idx = int(cleaned)
            if not catalog:
                catalog = self.list_models()
            ordered = flatten_sorted_models(catalog)
            if 1 <= idx <= len(ordered):
                chosen = ordered[idx - 1]
                return chosen.id, chosen.display_name
            raise FeishuAgentError(
                f"模型编号 `{idx}` 超出范围（当前可用编号：`1` ～ `{len(ordered)}`）。"
            )

        if catalog:
            matched = _match_model_in_catalog(cleaned, catalog)
            if matched is not None:
                return matched.id, matched.display_name

        # If input contains spaces (likely a display name) and cache was empty, try live fetch
        if " " in cleaned and not catalog:
            try:
                live = self.list_models()
            except FeishuAgentError:
                live = []
            matched = _match_model_in_catalog(cleaned, live)
            if matched is not None:
                return matched.id, matched.display_name

        return cleaned, None

    def inspect_context(
        self,
        session: ChatSession,
        *,
        conversation_id_override: str | None = None,
        pending_count: int = 0,
        active_running: bool = False,
        models: list[AvailableModel] | None = None,
        global_account_override: str | None = None,
    ) -> ContextSnapshot:
        """Build a full ContextSnapshot for the current chat session or an explicit conversation ID."""
        conv_id = (
            conversation_id_override
            if conversation_id_override is not None
            else session.agy_conversation_id
        )

        ws_entry = self.settings.workspaces.items.get(session.workspace_name)
        ws_path = (
            str(self.settings.resolve_workspace_path(session.workspace_name))
            if ws_entry
            else "(未配置)"
        )
        doc_entry = self.settings.docs.items.get(session.doc_alias) if session.doc_alias else None
        doc_target = doc_entry.target if doc_entry else ""

        if session.auto_approve_mode:
            auto_approve_summary = f"`{session.auto_approve_mode}`（当前会话覆盖）"
        elif self.settings.feishu.auto_approve_actions:
            auto_approve_summary = (
                f"`{', '.join(self.settings.feishu.auto_approve_actions)}`（全局默认）"
            )
        else:
            auto_approve_summary = "`off`（高风险均需确认）"

        transcript_path, meta_entry, source = (
            self._find_conversation_files(conv_id) if conv_id else (None, None, "agy")
        )

        title = ""
        workspace_uris: list[str] = []
        if isinstance(meta_entry, dict):
            summary = meta_entry.get("summary")
            if isinstance(summary, dict):
                title = str(summary.get("Title") or "").strip()
                uris = summary.get("WorkspaceURIs")
                if isinstance(uris, list):
                    workspace_uris = [str(u) for u in uris if u]

        # Stream-parse transcript.jsonl for exact token/context/turn telemetry
        transcript_size = 0
        created_at = ""
        last_active_at = ""
        last_model: str | None = None
        last_in = last_cache = last_out = 0
        total_in = total_cache = total_out = 0
        total_steps = user_turns = assistant_steps = tool_calls = tool_results = system_msgs = 0
        compaction_count = 0
        last_compaction_at = ""
        last_compaction_tokens = 0
        last_compaction_summary_tokens = 0
        compacted_since_last_turn = False
        first_user_title = ""

        if transcript_path is not None:
            try:
                transcript_size = transcript_path.stat().st_size
                with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        total_steps += 1
                        ts = str(obj.get("created_at") or "").strip()
                        if ts:
                            if not created_at:
                                created_at = ts
                            last_active_at = ts

                        tp = str(obj.get("type") or "")
                        if tp == "USER_INPUT":
                            user_turns += 1
                            if not first_user_title and obj.get("content"):
                                first_user_title = _extract_title_from_user_content(
                                    str(obj["content"])
                                )
                        elif tp == "PLANNER_RESPONSE":
                            assistant_steps += 1
                            compacted_since_last_turn = False
                            m_val = obj.get("model")
                            if isinstance(m_val, str) and m_val.strip():
                                last_model = m_val.strip()
                            step_in = int(obj.get("input_tokens") or 0)
                            step_cache = int(obj.get("cache_read_tokens") or 0)
                            step_out = int(obj.get("output_tokens") or 0)
                            total_in += step_in
                            total_cache += step_cache
                            total_out += step_out
                            if step_in or step_cache or step_out:
                                last_in = step_in
                                last_cache = step_cache
                                last_out = step_out
                            tcs = obj.get("tool_calls")
                            if isinstance(tcs, list):
                                tool_calls += len(tcs)
                        elif tp == "GENERIC":
                            tool_results += 1
                        elif tp == "SYSTEM_MESSAGE":
                            system_msgs += 1
                        elif "CHECKPOINT" in tp or "COMPACT" in tp:
                            compaction_count += 1
                            compacted_since_last_turn = True
                            if ts:
                                last_compaction_at = ts
                            cp_in = int(obj.get("input_tokens") or 0)
                            cp_cache = int(obj.get("cache_read_tokens") or 0)
                            cp_out = int(obj.get("output_tokens") or 0)
                            last_compaction_tokens = cp_in + cp_cache
                            last_compaction_summary_tokens = cp_out
            except OSError as exc:
                logger.warning("Failed to inspect transcript %s: %s", transcript_path, exc)

        if not title:
            title = first_user_title

        effective_account = self.resolve_effective_account(
            session,
            global_default_override=global_account_override,
        )
        effective_model = self.resolve_effective_model(
            session,
            transcript_model=last_model,
            models=models,
            account_name=effective_account.name,
        )
        # If inspecting an external conversation (not bound to session), prefer its own recorded model
        if conversation_id_override and last_model and conversation_id_override != session.agy_conversation_id:
            catalog = models if models is not None else self.get_cached_models()
            matched = _match_model_in_catalog(last_model, catalog)
            effective_model = EffectiveModelInfo(
                model_id=matched.id if matched else last_model,
                display_name=matched.display_name if matched else "",
                source="该对话最近一轮",
                last_turn_model=last_model,
            )

        last_context_tokens = (
            last_compaction_summary_tokens
            if compacted_since_last_turn and last_compaction_summary_tokens > 0
            else (last_in + last_cache)
        )
        cache_hit_rate = (
            round((last_cache / (last_in + last_cache)) * 100.0, 1)
            if (last_in + last_cache) > 0
            else None
        )
        model_for_window = (
            effective_model.model_id
            or effective_model.display_name
            or effective_model.last_turn_model
            or ""
        )
        window_tokens = estimate_context_window(model_for_window)
        window_usage_percent = (
            round((last_context_tokens / window_tokens) * 100.0, 1)
            if window_tokens and last_context_tokens > 0
            else (0.0 if window_tokens else None)
        )

        return ContextSnapshot(
            chat_id=session.chat_id,
            conversation_id=conv_id,
            short_id=(conv_id[:8] if conv_id else ""),
            title=title,
            source=(source if conv_id and transcript_path else ("agy" if conv_id else "new")),
            workspace_name=session.workspace_name,
            workspace_path=ws_path,
            workspace_uris=workspace_uris,
            doc_alias=session.doc_alias,
            doc_target=doc_target,
            effective_account=effective_account,
            effective_model=effective_model,
            context_window_tokens=window_tokens,
            has_transcript=(transcript_path is not None),
            transcript_size_bytes=transcript_size,
            created_at=format_iso_local(created_at),
            last_active_at=format_iso_local(last_active_at),
            last_input_tokens=last_in,
            last_cache_read_tokens=last_cache,
            last_context_tokens=last_context_tokens,
            last_output_tokens=last_out,
            cache_hit_rate=cache_hit_rate,
            window_usage_percent=window_usage_percent,
            total_input_tokens=total_in,
            total_cache_read_tokens=total_cache,
            total_output_tokens=total_out,
            total_steps=total_steps,
            user_turns=user_turns,
            assistant_steps=assistant_steps,
            tool_calls=tool_calls,
            tool_results=tool_results,
            system_messages=system_msgs,
            compaction_count=compaction_count,
            last_compaction_at=format_iso_local(last_compaction_at),
            last_compaction_tokens=last_compaction_tokens,
            last_compaction_summary_tokens=last_compaction_summary_tokens,
            compacted_since_last_turn=compacted_since_last_turn,
            sandbox=self.settings.agy.sandbox,
            mode=self.settings.agy.mode,
            dangerously_skip_permissions=self.settings.agy.dangerously_skip_permissions,
            allow_all_local_files=self.settings.agy.allow_all_local_files,
            effort=self.settings.agy.effort,
            timeout_seconds=self.settings.agy.timeout_seconds,
            mcp_server_name=self.settings.agy.mcp_server_name,
            auto_approve_summary=auto_approve_summary,
            send_image_dirs_count=len(self.settings.feishu.send_image_allowed_dirs),
            pending_count=pending_count,
            active_running=active_running,
        )
