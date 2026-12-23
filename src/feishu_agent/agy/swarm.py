"""Inspect local Antigravity `/swarm` state (`swarm.json`, `members.json`, `plan.json`, `board.jsonl`)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAgentError

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_PREFIX_RE = re.compile(r"^[0-9a-fA-F-]{4,64}$")
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z0-9][A-Za-z0-9_-]{0,31})")
_LEADING_MENTION_RE = re.compile(r"^@([A-Za-z0-9][A-Za-z0-9_-]{0,31})(?:[,:：]|\s+|$)")
_MD_NOISE_RE = re.compile(r"[`*_~#>]+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")

MemberState = Literal["working", "waiting", "stopped", "killed"]
SwarmStatus = Literal["active", "waiting", "completed"]


class SwarmMember(BaseModel):
    """One member (coordinator or worker) in a local Antigravity Swarm."""

    name: str
    conversation_id: str = ""
    role: str = "worker"
    state: MemberState = "waiting"
    model: str = ""
    compact_model: str = ""
    workspace_mode: str = "inherit"
    post_count: int = 0
    mention_in_count: int = 0
    mention_out_count: int = 0
    task_summary: str = ""
    last_post_seq: int = 0
    last_post_time: str = ""
    latest_activity: str = ""
    latest_activity_time: str = ""


class SwarmThread(BaseModel):
    """A parallel workgroup defined in `plan.json`."""

    id: str = ""
    title: str
    goal: str = ""
    tasks: list[str] = Field(default_factory=list)


class SwarmPost(BaseModel):
    """One message posted on the shared Swarm board (`board.jsonl`)."""

    seq: int
    agent: str
    text: str
    summary: str = ""
    time: str = ""
    kind: str = ""
    mentions: list[str] = Field(default_factory=list)


class SwarmEdge(BaseModel):
    """Directed `@mention` collaboration edge aggregated from `board.jsonl`."""

    source: str
    target: str
    count: int
    kind: Literal["dispatch", "report", "peer"] = "peer"


class SwarmSummary(BaseModel):
    """Lightweight metadata entry returned by `/swarm list`."""

    swarm_id: str
    short_id: str
    title: str = "(未命名 Swarm)"
    status: SwarmStatus = "waiting"
    source: Literal["agy", "antigravity-app"] = "agy"
    created_at: str = ""
    updated_at: str = ""
    updated_ts: float = 0.0
    member_count: int = 0
    working_count: int = 0
    waiting_count: int = 0
    killed_count: int = 0
    total_posts: int = 0


class SwarmSnapshot(BaseModel):
    """Full parsed snapshot of a local Swarm for Feishu cards and collaboration graphs."""

    swarm_id: str
    short_id: str
    title: str = "(未命名 Swarm)"
    status: SwarmStatus = "waiting"
    source: Literal["agy", "antigravity-app"] = "agy"
    created_at: str = ""
    updated_at: str = ""
    updated_ts: float = 0.0
    board_updated_ts: float = 0.0
    goal_title: str = ""
    goal_line: str = ""
    members: list[SwarmMember] = Field(default_factory=list)
    threads: list[SwarmThread] = Field(default_factory=list)
    posts: list[SwarmPost] = Field(default_factory=list)
    edges: list[SwarmEdge] = Field(default_factory=list)
    total_posts: int = 0
    working_count: int = 0
    waiting_count: int = 0
    killed_count: int = 0
    swarm_dir: str = ""
    coordinator_latest_reply: str = ""
    coordinator_reply_time: str = ""


def _compact_model_name(raw_model: str) -> str:
    clean = (raw_model or "").strip()
    if not clean:
        return ""
    for prefix in ("gemini-4-", "gemini-", "claude-"):
        if clean.lower().startswith(prefix):
            return clean[len(prefix) :]
    return clean


def _summarize_post_text(text: str, *, max_chars: int = 96) -> str:
    cleaned = _FENCED_CODE_RE.sub(" [代码] ", text or "")
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_NOISE_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "…"


def format_post_summary(post: SwarmPost) -> str:
    """Return post summary without redundant leading `@mention` tokens already shown after `→`."""
    text = post.summary.strip()
    if not text or not post.mentions:
        return text
    target_set = {m.lower() for m in post.mentions}
    target_set.add("all")
    rest = text
    while True:
        match = _LEADING_MENTION_RE.match(rest)
        if not match or match.group(1).lower() not in target_set:
            break
        rest = rest[match.end() :].lstrip(" ,:：-")
    return rest if rest else text


def _format_mtime(ts: float) -> str:
    if ts <= 0:
        return ""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def _read_latest_coordinator_reply(
    swarm_dir: Path,
    *,
    max_chars: int = 480,
) -> tuple[str, str]:
    """Read the latest non-empty visible coordinator reply from the conversation transcript tail."""
    transcript_path = swarm_dir.parent / "logs" / "transcript.jsonl"
    if not transcript_path.is_file():
        return "", ""
    try:
        size = transcript_path.stat().st_size
        read_bytes = min(size, 131_072)
        with transcript_path.open("rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            raw_chunk = fh.read(read_bytes).decode("utf-8", errors="ignore")
    except OSError:
        return "", ""

    lines = raw_chunk.splitlines()
    if size > 131_072 and lines:
        lines = lines[1:]

    for line in reversed(lines):
        s = line.strip()
        if not s or '"PLANNER_RESPONSE"' not in s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("type") != "PLANNER_RESPONSE":
            continue
        content = str(obj.get("content") or obj.get("response") or "").strip()
        if not content:
            continue
        compact = re.sub(r"\n{3,}", "\n\n", content)
        if len(compact) > max_chars:
            compact = compact[: max(1, max_chars - 1)].rstrip() + "…"
        clock = ""
        created_at = str(obj.get("created_at") or "").strip()
        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                clock = dt.astimezone().strftime("%H:%M:%S")
            except ValueError:
                clock = ""
        return compact, clock
    return "", ""


def _read_member_transcript_tail(
    brain_dir: Path,
    conv_id: str,
    *,
    max_chars: int = 420,
) -> tuple[str, str]:
    """Read a worker sub-agent's latest visible message or active tool summary from its transcript."""
    cid = (conv_id or "").strip()
    if not cid or "/" in cid or "\\" in cid or ".." in cid:
        return "", ""
    transcript_path = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript_path.is_file():
        return "", ""
    try:
        size = transcript_path.stat().st_size
        read_bytes = min(size, 65_536)
        with transcript_path.open("rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            raw_chunk = fh.read(read_bytes).decode("utf-8", errors="ignore")
    except OSError:
        return "", ""

    lines = raw_chunk.splitlines()
    if size > 65_536 and lines:
        lines = lines[1:]

    fallback_activity = ""
    fallback_clock = ""

    def _parse_clock(created_at: Any) -> str:
        raw_ts = str(created_at or "").strip()
        if not raw_ts:
            return ""
        try:
            return datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone().strftime("%H:%M:%S")
        except ValueError:
            return ""

    for line in reversed(lines):
        s = line.strip()
        if not s or '"PLANNER_RESPONSE"' not in s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("type") != "PLANNER_RESPONSE":
            continue
        content = str(obj.get("content") or obj.get("response") or "").strip()
        if content:
            compact = re.sub(r"\n{3,}", "\n\n", content)
            if len(compact) > max_chars:
                compact = compact[: max(1, max_chars - 1)].rstrip() + "…"
            return compact, _parse_clock(obj.get("created_at"))
        if not fallback_activity:
            tool_calls = obj.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = [
                    str(tc.get("name") or "").strip()
                    for tc in tool_calls
                    if isinstance(tc, dict) and str(tc.get("name") or "").strip()
                ]
                if names:
                    uniq = list(dict.fromkeys(names))[:4]
                    fallback_activity = "🔧 正在执行：" + "、".join(f"`{n}`" for n in uniq)
                    fallback_clock = _parse_clock(obj.get("created_at"))
            if not fallback_activity:
                thinking = str(obj.get("thinking") or "").strip()
                if thinking:
                    first_line = thinking.splitlines()[0].strip()
                    if len(first_line) > 160:
                        first_line = first_line[:159].rstrip() + "…"
                    fallback_activity = f"💭 {first_line}"
                    fallback_clock = _parse_clock(obj.get("created_at"))

    return fallback_activity, fallback_clock


def _resolve_member_state(raw: dict[str, Any]) -> MemberState:
    killed = bool(raw.get("killed", False))
    phase = str(raw.get("phase") or "").strip().upper()
    desired = str(raw.get("desired_state") or "").strip().upper()
    wake_mode = str(raw.get("wake_mode") or "").strip().lower()

    if killed or phase == "KILLED" or desired == "KILLED":
        return "killed"
    if phase == "STOPPED" or desired == "STOPPED":
        return "stopped"
    if wake_mode == "working":
        return "working"
    return "waiting"


def extract_board_mentions(
    text: str,
    valid_members: set[str],
    author: str,
) -> list[str]:
    """Extract resolved `@member` targets from a board post, ignoring code blocks."""
    stripped = _FENCED_CODE_RE.sub(" ", text or "")
    stripped = _INLINE_CODE_RE.sub(" ", stripped)
    seen: list[str] = []
    seen_set: set[str] = set()
    raw_hits = _MENTION_RE.findall(stripped)

    if any(hit.lower() == "all" for hit in raw_hits):
        for member in sorted(valid_members):
            if member != author and member not in seen_set:
                seen.append(member)
                seen_set.add(member)
        return seen

    lower_map = {m.lower(): m for m in valid_members}
    for hit in raw_hits:
        resolved = lower_map.get(hit.lower())
        if resolved and resolved != author and resolved not in seen_set:
            seen.append(resolved)
            seen_set.add(resolved)
    return seen


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_board_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    entries.append(obj)
    except OSError:
        return []
    return entries


def _latest_swarm_mtime(swarm_dir: Path) -> float:
    latest = 0.0
    for name in ("board.jsonl", "members.json", "plan.json", "swarm.json"):
        p = swarm_dir / name
        try:
            if p.is_file():
                latest = max(latest, p.stat().st_mtime)
        except OSError:
            continue
    return latest


def _latest_board_mtime(swarm_dir: Path) -> float:
    """Latest mtime of actual Swarm activity files (excluding `members.json` coordinator wake flips)."""
    latest = 0.0
    for name in ("board.jsonl", "plan.json", "swarm.json"):
        p = swarm_dir / name
        try:
            if p.is_file():
                latest = max(latest, p.stat().st_mtime)
        except OSError:
            continue
    return latest


def _infer_swarm_status(
    members: list[SwarmMember],
    posts: list[dict[str, Any]],
) -> SwarmStatus:
    """Classify overall swarm status from member states and latest coordinator post."""
    worker_working = any(
        m.state == "working"
        and m.role != "coordinator"
        and m.name.lower() not in ("coordinator", "monitor")
        for m in members
    )
    if worker_working:
        return "active"

    # Check if coordinator explicitly posted a `[done]` summary and no later non-[done] work followed
    last_coord_done_seq = 0
    last_active_worker_seq = 0
    for entry in posts:
        agent = str(entry.get("agent") or "").strip()
        seq = int(entry.get("seq") or 0)
        text = str(entry.get("text") or "").strip()
        is_done_post = text.lower().startswith("[done]") or bool(
            re.match(r"^@[A-Za-z0-9_-]+\s+\[done\]", text, re.IGNORECASE)
        )
        if agent == "coordinator":
            if text.lower().startswith("[done]"):
                last_coord_done_seq = max(last_coord_done_seq, seq)
        elif agent and agent.lower() != "monitor" and not is_done_post:
            last_active_worker_seq = max(last_active_worker_seq, seq)

    workers = [
        m for m in members if m.role != "coordinator" and m.name.lower() != "monitor"
    ]
    all_workers_killed = bool(workers) and all(m.state == "killed" for m in workers)

    if (
        (last_coord_done_seq > 0 and last_coord_done_seq >= last_active_worker_seq)
        or all_workers_killed
    ):
        return "completed"

    coord_working = any(
        m.state == "working" and (m.role == "coordinator" or m.name.lower() == "coordinator")
        for m in members
    )
    if coord_working:
        return "active"
    return "waiting"


def _sort_members(members: list[SwarmMember]) -> list[SwarmMember]:
    state_rank = {"working": 0, "waiting": 1, "stopped": 2, "killed": 3}

    def _key(m: SwarmMember) -> tuple[int, int, int, str]:
        if m.role == "coordinator" or m.name == "coordinator":
            return (0, 0, 0, m.name)
        is_monitor = 2 if m.name.lower() == "monitor" else 1
        return (is_monitor, state_rank.get(m.state, 9), -m.post_count, m.name)

    return sorted(members, key=_key)


def render_live_swarm_section(snapshot: SwarmSnapshot) -> str:
    """Render a compact live distributed Swarm status block for Feishu streaming cards."""
    status_badge = {
        "active": "🟢 并行运行中",
        "waiting": "💤 协同等待中",
        "completed": "✅ 已完成",
    }.get(snapshot.status, snapshot.status)

    header = f"🐝 **Swarm：{snapshot.title}**（{status_badge} · `{snapshot.total_posts}` 条留言）"
    lines: list[str] = [header]
    if snapshot.goal_line:
        lines.append(f"> {snapshot.goal_line}")

    # Compact member status grid
    state_icon = {
        "working": "🟢",
        "waiting": "💤",
        "stopped": "⏸",
        "killed": "⏹",
    }
    member_map = {m.name: m for m in snapshot.members}
    if snapshot.threads:
        lines.append("\n**并行任务线程**")
        for th in snapshot.threads[:4]:
            chips = []
            for tname in th.tasks:
                mem = member_map.get(tname)
                icon = state_icon.get(mem.state if mem else "waiting", "•")
                chips.append(f"{icon}`@{tname}`")
            chip_str = " ".join(chips)
            goal_hint = f" — {th.goal}" if th.goal else ""
            lines.append(f"- **{th.title}**（{chip_str}）{goal_hint}")

    if snapshot.members:
        stats: list[str] = []
        if snapshot.working_count > 0:
            stats.append(f"运行中 {snapshot.working_count}")
        if snapshot.waiting_count > 0:
            stats.append(f"待命 {snapshot.waiting_count}")
        if snapshot.killed_count > 0:
            stats.append(f"已结束 {snapshot.killed_count}")
        stat_str = f"（{' · '.join(stats)}）" if stats else ""
        lines.append(f"\n**成员状态**{stat_str}")
        for m in snapshot.members[:10]:
            icon = state_icon.get(m.state, "•")
            tags: list[str] = []
            if m.compact_model:
                tags.append(f"`{m.compact_model}`")
            if m.workspace_mode and m.workspace_mode != "inherit":
                tags.append(f"`[{m.workspace_mode}]`")
            if m.post_count > 0:
                tags.append(f"`{m.post_count}帖`")
            tag_str = (" " + " ".join(tags)) if tags else ""
            task_part = f" — {m.task_summary}" if m.task_summary else ""
            lines.append(f"- {icon} **@{m.name}**{tag_str}{task_part}")
        if len(snapshot.members) > 10:
            lines.append(f"- _… 其余 {len(snapshot.members) - 10} 名成员_")

    # Latest board posts
    if snapshot.posts:
        recent = snapshot.posts[-4:]
        lines.append("\n**最新留言板动态**")
        for post in recent:
            target_str = (
                " → " + ", ".join(f"`@{t}`" for t in post.mentions[:2])
                if post.mentions
                else ""
            )
            time_part = f"`{post.time.split()[-1]}` " if post.time else ""
            lines.append(
                f"- `#{post.seq}` {time_part}**@{post.agent}**{target_str}：{format_post_summary(post)}"
            )

    return "\n".join(lines)


class SwarmInspectorService:
    """Read-only inspector for local Antigravity `/swarm` state directories."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _app_data_dirs(self) -> list[tuple[Path, Literal["agy", "antigravity-app"]]]:
        resolved: list[tuple[Path, Literal["agy", "antigravity-app"]]] = []
        seen: set[Path] = set()
        for raw in self.settings.conversations.app_data_dirs:
            p = Path(raw).expanduser().resolve()
            if p in seen:
                continue
            seen.add(p)
            source: Literal["agy", "antigravity-app"] = (
                "agy" if "antigravity-cli" in p.name else "antigravity-app"
            )
            resolved.append((p, source))
        return resolved

    def _discover_swarm_dirs(
        self,
    ) -> list[tuple[str, Path, Literal["agy", "antigravity-app"], float]]:
        """Return `(swarm_id, swarm_dir, source, latest_mtime)` sorted newest first."""
        found: dict[str, tuple[Path, Literal["agy", "antigravity-app"], float]] = {}
        for base_dir, source in self._app_data_dirs():
            brain_dir = base_dir / "brain"
            if not brain_dir.is_dir():
                continue
            try:
                children = list(brain_dir.iterdir())
            except OSError:
                continue
            for conv_dir in children:
                if not conv_dir.is_dir():
                    continue
                swarm_dir = conv_dir / ".system_generated" / "swarm"
                swarm_meta_file = swarm_dir / "swarm.json"
                if not swarm_meta_file.is_file():
                    continue
                meta = _read_json_file(swarm_meta_file)
                swarm_id = str(meta.get("swarm_id") or conv_dir.name).strip().lower()
                if not swarm_id:
                    continue
                mtime = _latest_swarm_mtime(swarm_dir)
                prev = found.get(swarm_id)
                if prev is None or mtime > prev[2]:
                    found[swarm_id] = (swarm_dir, source, mtime)

        items = [(sid, sdir, src, mt) for sid, (sdir, src, mt) in found.items()]
        items.sort(key=lambda item: item[3], reverse=True)
        return items

    def has_swarm(self, conversation_id: str | None) -> bool:
        """Fast check whether `conversation_id` has a local `.system_generated/swarm/swarm.json`."""
        cid = (conversation_id or "").strip().lower()
        if not cid:
            return False
        for base_dir, _ in self._app_data_dirs():
            candidate = base_dir / "brain" / cid / ".system_generated" / "swarm" / "swarm.json"
            if candidate.is_file():
                return True
        return False

    def _find_swarm_dir(
        self,
        id_or_prefix: str,
    ) -> tuple[str, Path, Literal["agy", "antigravity-app"], float] | None:
        clean = (id_or_prefix or "").strip().lower()
        if not clean:
            return None

        # Fast direct lookup for exact UUID
        if _UUID_RE.match(clean):
            for base_dir, source in self._app_data_dirs():
                sdir = base_dir / "brain" / clean / ".system_generated" / "swarm"
                if (sdir / "swarm.json").is_file():
                    return (clean, sdir, source, _latest_swarm_mtime(sdir))

        if not _PREFIX_RE.match(clean):
            return None

        matches = [item for item in self._discover_swarm_dirs() if item[0].startswith(clean)]
        if not matches:
            return None
        if len(matches) > 1:
            preview = ", ".join(f"`{m[0][:8]}`" for m in matches[:5])
            raise FeishuAgentError(
                f"Swarm ID 前缀 `{id_or_prefix}` 匹配到多个会话（{preview}），请多输入几位字符。"
            )
        return matches[0]

    def list_swarms(
        self,
        *,
        limit: int = 12,
        query: str = "",
    ) -> list[SwarmSummary]:
        """List discovered local Swarms sorted by most recent activity."""
        q = (query or "").strip().lower()
        summaries: list[SwarmSummary] = []
        for swarm_id, swarm_dir, source, mtime in self._discover_swarm_dirs():
            snap = self._parse_swarm_dir(swarm_id, swarm_dir, source, mtime, max_posts=0)
            if q and q not in snap.title.lower() and q not in snap.swarm_id and q not in snap.goal_title.lower():
                continue
            summaries.append(
                SwarmSummary(
                    swarm_id=snap.swarm_id,
                    short_id=snap.short_id,
                    title=snap.title,
                    status=snap.status,
                    source=snap.source,
                    created_at=snap.created_at,
                    updated_at=snap.updated_at,
                    updated_ts=snap.updated_ts,
                    member_count=len(snap.members),
                    working_count=snap.working_count,
                    waiting_count=snap.waiting_count,
                    killed_count=snap.killed_count,
                    total_posts=snap.total_posts,
                )
            )
            if len(summaries) >= max(1, limit):
                break
        return summaries

    def get_swarm_fingerprint(self, swarm_id: str) -> tuple[tuple[int, int], ...] | None:
        """Return lightweight `(mtime_ns, size)` fingerprint across Swarm state files (zero JSON parses)."""
        located = self._find_swarm_dir(swarm_id)
        if located is None:
            return None
        _, swarm_dir, _, _ = located
        parts: list[tuple[int, int]] = []
        for name in ("board.jsonl", "members.json", "plan.json", "swarm.json"):
            p = swarm_dir / name
            try:
                st = p.stat()
                parts.append((st.st_mtime_ns, st.st_size))
            except OSError:
                parts.append((0, 0))
        return tuple(parts)

    def inspect_swarm(
        self,
        id_or_prefix: str,
        *,
        max_posts: int = 20,
    ) -> SwarmSnapshot | None:
        """Load and parse a full `SwarmSnapshot` for an exact conversation ID or unique prefix."""
        located = self._find_swarm_dir(id_or_prefix)
        if located is None:
            return None
        swarm_id, swarm_dir, source, mtime = located
        return self._parse_swarm_dir(swarm_id, swarm_dir, source, mtime, max_posts=max_posts)

    def _parse_swarm_dir(
        self,
        swarm_id: str,
        swarm_dir: Path,
        source: Literal["agy", "antigravity-app"],
        mtime: float,
        *,
        max_posts: int = 20,
    ) -> SwarmSnapshot:
        swarm_meta = _read_json_file(swarm_dir / "swarm.json")
        members_doc = _read_json_file(swarm_dir / "members.json")
        plan_doc = _read_json_file(swarm_dir / "plan.json")
        raw_posts = _read_board_entries(swarm_dir / "board.jsonl")

        raw_members = members_doc.get("members")
        members_map: dict[str, dict[str, Any]] = (
            raw_members if isinstance(raw_members, dict) else {}
        )

        # Ensure any author present on the board appears in the member roster
        member_names: set[str] = set(members_map.keys())
        for entry in raw_posts:
            agent = str(entry.get("agent") or "").strip()
            if agent and agent not in member_names:
                member_names.add(agent)

        plan_goal = plan_doc.get("goal") if isinstance(plan_doc.get("goal"), dict) else {}
        plan_tasks = plan_doc.get("tasks") if isinstance(plan_doc.get("tasks"), dict) else {}
        raw_threads = plan_doc.get("threads") if isinstance(plan_doc.get("threads"), list) else []

        threads: list[SwarmThread] = []
        for t in raw_threads:
            if not isinstance(t, dict):
                continue
            t_title = str(t.get("title") or "").strip()
            if not t_title:
                continue
            t_tasks = [str(x).strip() for x in (t.get("tasks") or []) if str(x).strip()]
            threads.append(
                SwarmThread(
                    id=str(t.get("id") or "").strip(),
                    title=t_title,
                    goal=str(t.get("goal") or "").strip(),
                    tasks=t_tasks,
                )
            )

        # Aggregate board posts, mention edges, and per-member stats
        post_counts: dict[str, int] = {}
        mention_in: dict[str, int] = {}
        mention_out: dict[str, int] = {}
        last_post_seq: dict[str, int] = {}
        last_post_time: dict[str, str] = {}
        brief_snippets: dict[str, str] = {}
        edge_counts: dict[tuple[str, str], int] = {}
        parsed_posts: list[SwarmPost] = []

        for idx, entry in enumerate(raw_posts, start=1):
            seq = int(entry.get("seq") or idx)
            agent = str(entry.get("agent") or "unknown").strip() or "unknown"
            text = str(entry.get("text") or "")
            post_time = str(entry.get("time") or "").strip()
            kind = str(entry.get("kind") or "").strip()
            mentions = extract_board_mentions(text, member_names, agent)

            post_counts[agent] = post_counts.get(agent, 0) + 1
            last_post_seq[agent] = seq
            if post_time:
                last_post_time[agent] = post_time

            for target in mentions:
                mention_out[agent] = mention_out.get(agent, 0) + 1
                mention_in[target] = mention_in.get(target, 0) + 1
                edge_counts[(agent, target)] = edge_counts.get((agent, target), 0) + 1
                if (
                    kind == "brief"
                    and target not in brief_snippets
                    and text.lstrip().lower().startswith(f"@{target.lower()}")
                ):
                    # Only treat a brief directly addressed to `@target` as that member's task summary
                    cleaned_brief = re.sub(
                        rf"^@{re.escape(target)}\s+",
                        "",
                        text.strip(),
                        flags=re.IGNORECASE,
                    )
                    brief_snippets[target] = _summarize_post_text(cleaned_brief, max_chars=70)

            parsed_posts.append(
                SwarmPost(
                    seq=seq,
                    agent=agent,
                    text=text,
                    summary=_summarize_post_text(text, max_chars=96),
                    time=post_time,
                    kind=kind,
                    mentions=mentions,
                )
            )

        brain_dir = swarm_dir.parents[2] if len(swarm_dir.parents) >= 3 else swarm_dir.parent
        members: list[SwarmMember] = []
        for name in member_names:
            raw_m = members_map.get(name) or {}
            role = str(raw_m.get("role") or ("coordinator" if name == "coordinator" else "worker"))
            model_str = str(
                raw_m.get("applied_model")
                or raw_m.get("model")
                or raw_m.get("desired_model")
                or ""
            ).strip()
            task_summary = str(plan_tasks.get(name) or brief_snippets.get(name) or "").strip()
            conv_id_str = str(raw_m.get("conversation_id") or "").strip()
            latest_act, latest_act_time = ("", "")
            if role != "coordinator" and name != "coordinator" and conv_id_str:
                latest_act, latest_act_time = _read_member_transcript_tail(brain_dir, conv_id_str)
            members.append(
                SwarmMember(
                    name=name,
                    conversation_id=conv_id_str,
                    role=role,
                    state=_resolve_member_state(raw_m) if raw_m else "waiting",
                    model=model_str,
                    compact_model=_compact_model_name(model_str),
                    workspace_mode=str(raw_m.get("workspace_mode") or "inherit").strip(),
                    post_count=post_counts.get(name, 0),
                    mention_in_count=mention_in.get(name, 0),
                    mention_out_count=mention_out.get(name, 0),
                    task_summary=task_summary,
                    last_post_seq=last_post_seq.get(name, 0),
                    last_post_time=last_post_time.get(name, ""),
                    latest_activity=latest_act,
                    latest_activity_time=latest_act_time,
                )
            )

        sorted_members = _sort_members(members)
        working_count = sum(1 for m in sorted_members if m.state == "working")
        waiting_count = sum(1 for m in sorted_members if m.state == "waiting")
        killed_count = sum(1 for m in sorted_members if m.state == "killed")

        edges: list[SwarmEdge] = []
        for (src, dst), count in sorted(edge_counts.items(), key=lambda x: (-x[1], x[0])):
            if src == "coordinator":
                ekind: Literal["dispatch", "report", "peer"] = "dispatch"
            elif dst == "coordinator":
                ekind = "report"
            else:
                ekind = "peer"
            edges.append(SwarmEdge(source=src, target=dst, count=count, kind=ekind))

        goal_title = str(plan_goal.get("title") or "").strip()
        goal_line = str(plan_goal.get("line") or "").strip()
        title = (
            str(members_doc.get("title") or "").strip()
            or goal_title
            or f"Swarm {swarm_id[:8]}"
        )
        status = _infer_swarm_status(sorted_members, raw_posts)
        returned_posts = parsed_posts[-max_posts:] if max_posts > 0 else []
        coord_reply, coord_reply_time = _read_latest_coordinator_reply(swarm_dir)

        return SwarmSnapshot(
            swarm_id=swarm_id,
            short_id=swarm_id[:8],
            title=title,
            status=status,
            source=source,
            created_at=str(swarm_meta.get("created_at") or "").strip(),
            updated_at=_format_mtime(mtime),
            updated_ts=mtime,
            board_updated_ts=_latest_board_mtime(swarm_dir),
            goal_title=goal_title,
            goal_line=goal_line,
            members=sorted_members,
            threads=threads,
            posts=returned_posts,
            edges=edges,
            total_posts=len(raw_posts),
            working_count=working_count,
            waiting_count=waiting_count,
            killed_count=killed_count,
            swarm_dir=str(swarm_dir),
            coordinator_latest_reply=coord_reply,
            coordinator_reply_time=coord_reply_time,
        )
