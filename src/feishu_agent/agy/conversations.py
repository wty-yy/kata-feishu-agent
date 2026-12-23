"""Access and message local Antigravity CLI (`agy`) and Antigravity App conversations."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from feishu_agent.agy.runner import AgyRunner, build_sanitized_env
from feishu_agent.config import Settings
from feishu_agent.exceptions import AuthorizationError, FeishuAgentError
from feishu_agent.protocols import AgyRunnerProtocol

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_UUID_SEARCH_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
_CONV_FLAG_RE = re.compile(
    r"--conversation(?:=|\s+)([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
_PREFIX_RE = re.compile(r"^[0-9a-fA-F-]{6,64}$")
_CLI_ROW_RE = re.compile(
    r"^(?P<id>[0-9a-fA-F-]{36})\s+"
    r"(?P<size>\d+(?:\.\d+)?\s*[KMGT]?B)\s+"
    r"(?P<modified>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+"
    r"(?P<status>\S+)\s+"
    r"(?P<title>.*)$"
)
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_EXTRA_TAG_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>.*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>",
    re.DOTALL,
)


class TmuxAgyPane(BaseModel):
    """A live local tmux pane running an interactive `agy` conversation."""

    pane_target: str
    pane_id: str
    pane_pid: int
    command: str = ""
    cwd: str = ""
    title: str = ""
    conversation_id: str = ""


class LocalConversationSummary(BaseModel):
    """Metadata summary of a local `agy` CLI or Antigravity App conversation."""

    conversation_id: str
    short_id: str
    title: str = "(untitled)"
    status: str = "idle"
    modified: str = ""
    size: str = ""
    source: Literal["agy", "antigravity-app"] = "agy"
    has_transcript: bool = False
    tmux_pane: str = ""
    tmux_cwd: str = ""


class ConversationMessage(BaseModel):
    """A single cleaned user or assistant message extracted from a conversation transcript."""

    step_index: int
    role: Literal["user", "assistant"]
    created_at: str = ""
    content: str
    tool_names: list[str] = Field(default_factory=list)


class ConversationTranscript(BaseModel):
    """Structured recent transcript of a local Antigravity conversation."""

    conversation_id: str
    short_id: str
    title: str = "(untitled)"
    status: str = "idle"
    modified: str = ""
    total_messages: int = 0
    returned_messages: int = 0
    truncated: bool = False
    messages: list[ConversationMessage] = Field(default_factory=list)
    markdown: str = ""


def clean_user_input(raw: str) -> str:
    """Strip Antigravity XML wrappers from `USER_INPUT` transcript content."""
    text = (raw or "").strip()
    match = _USER_REQUEST_RE.search(text)
    if match:
        return match.group(1).strip()
    cleaned = _EXTRA_TAG_RE.sub("", text).strip()
    return cleaned or text


def parse_cli_conversations_output(stdout: str) -> list[LocalConversationSummary]:
    """Parse `agy conversations list --limit 0` table output into structured summaries."""
    items: list[LocalConversationSummary] = []
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _CLI_ROW_RE.match(line)
        if not m:
            continue
        conv_id = m.group("id").lower()
        title = m.group("title").strip() or "(untitled)"
        items.append(
            LocalConversationSummary(
                conversation_id=conv_id,
                short_id=conv_id[:8],
                title=title,
                status=m.group("status").strip(),
                modified=m.group("modified").strip(),
                size=m.group("size").strip(),
                source="agy",
            )
        )
    return items


def discover_tmux_agy_panes() -> list[TmuxAgyPane]:
    """Discover live local tmux panes running interactive `agy` sessions and map each to its UUID."""
    tmux_bin = shutil.which("tmux")
    if not tmux_bin:
        return []
    try:
        tmux_proc = subprocess.run(
            [
                tmux_bin,
                "list-panes",
                "-a",
                "-F",
                "#{session_name}:#{window_index}.#{pane_index}\t#{pane_id}\t#{pane_pid}\t"
                "#{pane_current_command}\t#{pane_current_path}\t#{pane_title}",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if tmux_proc.returncode != 0 or not tmux_proc.stdout.strip():
        return []

    children_by_ppid: dict[int, list[int]] = {}
    cmdlines_by_pid: dict[int, str] = {}
    try:
        ps_proc = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,args="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if ps_proc.returncode == 0:
            for raw_line in ps_proc.stdout.splitlines():
                parts = raw_line.strip().split(None, 2)
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    pid = int(parts[0])
                    ppid = int(parts[1])
                    children_by_ppid.setdefault(ppid, []).append(pid)
                    cmdlines_by_pid[pid] = parts[2] if len(parts) > 2 else ""
    except (OSError, subprocess.SubprocessError):
        pass

    panes: list[TmuxAgyPane] = []
    for raw_row in tmux_proc.stdout.splitlines():
        cols = raw_row.split("\t", 5)
        if len(cols) < 6:
            continue
        pane_target, pane_id, raw_pid, cmd_name, cwd, title = cols
        if not raw_pid.isdigit():
            continue
        pane_pid = int(raw_pid)

        # BFS over the pane process tree to find agy processes and open conversation locks
        queue: list[int] = [pane_pid]
        seen_pids: set[int] = set()
        has_agy_proc = cmd_name.lower().startswith("agy") or "--conversation" in title
        presence_conv: str = ""
        fallback_convs: list[str] = []

        while queue:
            pid = queue.pop(0)
            if pid in seen_pids:
                continue
            seen_pids.add(pid)

            cmdline = cmdlines_by_pid.get(pid, "")
            if cmdline:
                first_tok = Path(cmdline.split(None, 1)[0]).name.lower()
                if first_tok.startswith("agy"):
                    has_agy_proc = True
                m_flag = _CONV_FLAG_RE.search(cmdline)
                if m_flag:
                    fallback_convs.append(m_flag.group(1).lower())

            fd_dir = Path(f"/proc/{pid}/fd")
            if fd_dir.is_dir():
                try:
                    fd_entries = list(fd_dir.iterdir())
                except OSError:
                    fd_entries = []
                for fd_path in fd_entries:
                    try:
                        link_target = os.readlink(fd_path)
                    except OSError:
                        continue
                    base_name = os.path.basename(link_target)
                    if "/presence/" in link_target and base_name.endswith(".lock"):
                        m_uuid = _UUID_SEARCH_RE.search(base_name)
                        if m_uuid:
                            presence_conv = m_uuid.group(1).lower()
                            has_agy_proc = True
                            break
                    elif "/conversations/" in link_target and base_name.endswith(".db"):
                        m_uuid = _UUID_SEARCH_RE.search(base_name)
                        if m_uuid:
                            fallback_convs.append(m_uuid.group(1).lower())
                            has_agy_proc = True

            if presence_conv:
                break
            queue.extend(children_by_ppid.get(pid, []))

        if not has_agy_proc:
            continue

        conv_id = presence_conv
        if not conv_id and fallback_convs:
            conv_id = fallback_convs[0]
        if not conv_id:
            m_title = _CONV_FLAG_RE.search(title)
            if m_title:
                conv_id = m_title.group(1).lower()

        panes.append(
            TmuxAgyPane(
                pane_target=pane_target.strip(),
                pane_id=pane_id.strip(),
                pane_pid=pane_pid,
                command=cmd_name.strip(),
                cwd=cwd.strip(),
                title=title.strip(),
                conversation_id=conv_id,
            )
        )
    return panes


class LocalConversationsService:
    """Lists, reads, and sends messages to local `agy` CLI and Antigravity App conversations."""

    def __init__(
        self,
        settings: Settings,
        *,
        agy_runner: AgyRunnerProtocol | None = None,
    ) -> None:
        self.settings = settings
        self._agy_runner = agy_runner

    def _require_enabled(self) -> None:
        if not self.settings.conversations.enabled:
            raise AuthorizationError(
                "Local Antigravity conversation access is disabled in config.yaml "
                "(conversations.enabled=false)."
            )

    def _require_send_enabled(self) -> None:
        self._require_enabled()
        if not self.settings.conversations.allow_send:
            raise AuthorizationError(
                "Sending messages to local Antigravity conversations is disabled in config.yaml "
                "(conversations.allow_send=false)."
            )

    def _brain_roots(self) -> list[tuple[Path, Literal["agy", "antigravity-app"]]]:
        roots: list[tuple[Path, Literal["agy", "antigravity-app"]]] = []
        seen: set[Path] = set()
        for raw_dir in self.settings.conversations.app_data_dirs:
            base = Path(raw_dir).expanduser().resolve()
            brain = base / "brain"
            if brain in seen:
                continue
            seen.add(brain)
            source: Literal["agy", "antigravity-app"] = (
                "agy" if "cli" in base.name.lower() else "antigravity-app"
            )
            roots.append((brain, source))
        return roots

    def _find_transcript_path(self, conversation_id: str) -> Path | None:
        if not _UUID_RE.match(conversation_id):
            return None
        for brain_root, _ in self._brain_roots():
            if not brain_root.is_dir():
                continue
            candidate = (
                brain_root / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
            ).resolve()
            if candidate.is_relative_to(brain_root) and candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _extract_first_title_from_transcript(transcript_path: Path) -> str:
        try:
            with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
                for _ in range(30):
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "USER_INPUT" and obj.get("content"):
                        cleaned = clean_user_input(str(obj["content"]))
                        first_line = next(
                            (ln.strip() for ln in cleaned.splitlines() if ln.strip()),
                            "",
                        )
                        if first_line:
                            return (
                                first_line[:60] + "..."
                                if len(first_line) > 60
                                else first_line
                            )
        except OSError:
            return "(untitled)"
        return "(untitled)"

    def _query_cli_conversations(self) -> list[LocalConversationSummary]:
        cmd = [self.settings.agy.binary, "conversations", "list", "--limit", "0"]
        env = build_sanitized_env(os.environ, self.settings.agy.strip_env_prefixes)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                env=env,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        return parse_cli_conversations_output(proc.stdout)

    def _scan_brain_directories(
        self,
        existing: dict[str, LocalConversationSummary],
    ) -> None:
        for brain_root, source in self._brain_roots():
            if not brain_root.is_dir():
                continue
            try:
                entries = list(brain_root.iterdir())
            except OSError:
                continue
            for entry in entries:
                conv_id = entry.name.lower()
                if not _UUID_RE.match(conv_id) or not entry.is_dir():
                    continue
                transcript = entry / ".system_generated" / "logs" / "transcript.jsonl"
                has_transcript = transcript.is_file()
                if conv_id in existing:
                    if has_transcript:
                        existing[conv_id].has_transcript = True
                    continue
                if not has_transcript:
                    continue
                try:
                    stat = transcript.stat()
                    modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                    size_kb = max(1, stat.st_size // 1024)
                    size_str = f"{size_kb} KB" if size_kb < 1024 else f"{size_kb / 1024:.1f} MB"
                except OSError:
                    modified = ""
                    size_str = ""
                title = self._extract_first_title_from_transcript(transcript)
                existing[conv_id] = LocalConversationSummary(
                    conversation_id=conv_id,
                    short_id=conv_id[:8],
                    title=title,
                    status="idle",
                    modified=modified,
                    size=size_str,
                    source=source,
                    has_transcript=True,
                )

    def _discover_tmux_panes(self) -> list[TmuxAgyPane]:
        return discover_tmux_agy_panes()

    def find_tmux_pane(
        self,
        *,
        conversation_id: str = "",
        tmux_pane: str = "",
    ) -> TmuxAgyPane | None:
        """Find a live tmux `agy` pane by exact pane target/ID or conversation UUID/prefix."""
        panes = self._discover_tmux_panes()
        clean_pane = (tmux_pane or "").strip()
        if clean_pane:
            for pane in panes:
                if clean_pane in (pane.pane_target, pane.pane_id):
                    return pane
            return None

        clean_conv = (conversation_id or "").strip().lower()
        if not clean_conv:
            return None
        for pane in panes:
            if pane.conversation_id and pane.conversation_id == clean_conv:
                return pane
        matches = [
            pane
            for pane in panes
            if pane.conversation_id and pane.conversation_id.startswith(clean_conv)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    async def _dispatch_to_tmux_pane(self, pane: TmuxAgyPane, message: str) -> None:
        """Inject `message` into a live tmux `agy` TUI pane via bracketed paste + Enter (non-blocking)."""
        tmux_bin = shutil.which("tmux")
        if not tmux_bin:
            raise FeishuAgentError("tmux binary is not available on this host.")

        payload = message.rstrip("\r\n")
        if not payload:
            raise FeishuAgentError("message must not be empty.")

        target = pane.pane_id or pane.pane_target
        buf_name = f"feishu_send_{secrets.token_hex(6)}"

        def _paste() -> None:
            set_proc = subprocess.run(
                [tmux_bin, "set-buffer", "-b", buf_name, "--", payload],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if set_proc.returncode != 0:
                detail = (set_proc.stderr or set_proc.stdout).strip()
                raise FeishuAgentError(f"tmux set-buffer failed for {pane.pane_target}: {detail}")

            paste_proc = subprocess.run(
                [tmux_bin, "paste-buffer", "-d", "-p", "-b", buf_name, "-t", target],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if paste_proc.returncode != 0:
                subprocess.run(
                    [tmux_bin, "delete-buffer", "-b", buf_name],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                detail = (paste_proc.stderr or paste_proc.stdout).strip()
                raise FeishuAgentError(f"tmux paste-buffer failed for {pane.pane_target}: {detail}")

        def _submit() -> None:
            enter_proc = subprocess.run(
                [tmux_bin, "send-keys", "-t", target, "Enter"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if enter_proc.returncode != 0:
                detail = (enter_proc.stderr or enter_proc.stdout).strip()
                raise FeishuAgentError(f"tmux send-keys Enter failed for {pane.pane_target}: {detail}")

        await asyncio.to_thread(_paste)
        await asyncio.sleep(0.2)
        await asyncio.to_thread(_submit)

    def _dispatch_async_turn(
        self,
        *,
        conversation_id: str,
        message: str,
        workspace_path: Path,
        model: str | None = None,
    ) -> tuple[int, Path]:
        """Launch a detached headless `agy` turn so cross-session work survives after MCP returns."""
        runner = AgyRunner(self.settings)
        cmd = runner.build_command(
            prompt=message,
            conversation_id=conversation_id,
            model=model,
        )
        env = build_sanitized_env(os.environ, self.settings.agy.strip_env_prefixes)
        log_dir = self.settings.resolved_db_path.parent / "async_dispatches"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"{conversation_id[:8]}_{stamp}_{secrets.token_hex(3)}.log"

        try:
            with log_path.open("wb") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(workspace_path),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
        except OSError as exc:
            raise FeishuAgentError(
                f"Failed to launch detached async agy turn for `{conversation_id}`: {exc}"
            ) from exc
        return int(proc.pid), log_path

    def list_conversations(
        self,
        *,
        query: str = "",
        limit: int = 20,
        status: str = "",
    ) -> list[LocalConversationSummary]:
        """List local `agy` CLI and Antigravity App conversations sorted newest-first."""
        self._require_enabled()

        by_id: dict[str, LocalConversationSummary] = {}
        for item in self._query_cli_conversations():
            by_id[item.conversation_id] = item
        self._scan_brain_directories(by_id)

        pane_by_conv = {
            pane.conversation_id: pane
            for pane in self._discover_tmux_panes()
            if pane.conversation_id
        }
        for conv_id, pane in pane_by_conv.items():
            if conv_id in by_id:
                by_id[conv_id].tmux_pane = pane.pane_target
                by_id[conv_id].tmux_cwd = pane.cwd

        items = list(by_id.values())
        q = (query or "").strip().lower()
        if q:
            items = [
                it
                for it in items
                if q in it.title.lower() or q in it.conversation_id.lower()
            ]
        st = (status or "").strip().lower()
        if st:
            items = [it for it in items if it.status.lower() == st]

        # Sort newest modified first; active status breaks ties on same minute
        items.sort(
            key=lambda it: (it.modified or "", 1 if it.status == "active" else 0, it.conversation_id),
            reverse=True,
        )
        if limit > 0:
            items = items[:limit]
        return items

    def resolve_conversation(self, id_or_prefix: str) -> LocalConversationSummary:
        """Resolve a full UUID or unambiguous prefix (>= 6 chars) to a local conversation."""
        self._require_enabled()
        raw = (id_or_prefix or "").strip().lower()
        if not raw or not _PREFIX_RE.match(raw):
            raise FeishuAgentError(
                f"Invalid conversation ID or prefix '{id_or_prefix}'. "
                "Provide at least 6 hex characters (e.g. `509fe88e` or full UUID)."
            )

        all_items = self.list_conversations(limit=0)
        exact = [it for it in all_items if it.conversation_id == raw]
        if exact:
            return exact[0]

        matches = [it for it in all_items if it.conversation_id.startswith(raw)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            preview = ", ".join(f"{m.short_id} ({m.title[:30]})" for m in matches[:5])
            raise FeishuAgentError(
                f"Ambiguous conversation prefix '{id_or_prefix}' matches {len(matches)} items: {preview}"
            )
        raise FeishuAgentError(f"Local conversation not found: '{id_or_prefix}'")

    @staticmethod
    def _load_full_contents(
        transcript_full_path: Path,
        needed_steps: set[int],
    ) -> dict[int, str]:
        if not needed_steps or not transcript_full_path.is_file():
            return {}
        hydrated: dict[int, str] = {}
        try:
            with transcript_full_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    idx = obj.get("step_index")
                    if isinstance(idx, int) and idx in needed_steps:
                        content = obj.get("content")
                        if isinstance(content, str) and content.strip():
                            hydrated[idx] = content
                        if len(hydrated) == len(needed_steps):
                            break
        except OSError:
            return hydrated
        return hydrated

    def read_conversation(
        self,
        id_or_prefix: str,
        *,
        last_n_turns: int = 10,
        max_chars: int = 20000,
        include_tool_names: bool = False,
    ) -> ConversationTranscript:
        """Read cleaned user/assistant messages from a local conversation's transcript."""
        self._require_enabled()
        summary = self.resolve_conversation(id_or_prefix)
        transcript_path = self._find_transcript_path(summary.conversation_id)
        if transcript_path is None:
            raise FeishuAgentError(
                f"Transcript file not found locally for conversation `{summary.conversation_id}`."
            )

        parsed_rows: list[tuple[ConversationMessage, bool]] = []
        pending_tools: list[str] = []

        try:
            with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    msg_type = obj.get("type")
                    step_idx = int(obj.get("step_index") or 0)
                    created_at = str(obj.get("created_at") or "")
                    truncated_fields = obj.get("truncated_fields") or []
                    is_content_truncated = isinstance(truncated_fields, list) and (
                        "content" in truncated_fields
                    )

                    if msg_type == "USER_INPUT" and obj.get("source") == "USER_EXPLICIT":
                        raw_content = str(obj.get("content") or "")
                        cleaned = clean_user_input(raw_content)
                        if cleaned:
                            pending_tools = []
                            parsed_rows.append(
                                (
                                    ConversationMessage(
                                        step_index=step_idx,
                                        role="user",
                                        created_at=created_at,
                                        content=cleaned,
                                    ),
                                    is_content_truncated,
                                )
                            )
                    elif msg_type == "PLANNER_RESPONSE":
                        tool_calls = obj.get("tool_calls") or []
                        if isinstance(tool_calls, list):
                            for tc in tool_calls:
                                if isinstance(tc, dict) and tc.get("name"):
                                    pending_tools.append(str(tc["name"]))
                        content = obj.get("content")
                        if isinstance(content, str) and content.strip():
                            parsed_rows.append(
                                (
                                    ConversationMessage(
                                        step_index=step_idx,
                                        role="assistant",
                                        created_at=created_at,
                                        content=content.strip(),
                                        tool_names=list(pending_tools) if include_tool_names else [],
                                    ),
                                    is_content_truncated,
                                )
                            )
                            pending_tools = []
        except OSError as exc:
            raise FeishuAgentError(
                f"Failed to read transcript for `{summary.conversation_id}`: {exc}"
            ) from exc

        total_messages = len(parsed_rows)
        limit_msgs = max(1, last_n_turns) * 2
        selected = parsed_rows[-limit_msgs:] if total_messages > limit_msgs else parsed_rows

        needed_steps = {msg.step_index for msg, was_trunc in selected if was_trunc}
        if needed_steps:
            full_path = transcript_path.with_name("transcript_full.jsonl")
            hydrated = self._load_full_contents(full_path, needed_steps)
            for msg, _ in selected:
                if msg.step_index in hydrated:
                    raw_full = hydrated[msg.step_index]
                    msg.content = (
                        clean_user_input(raw_full) if msg.role == "user" else raw_full.strip()
                    )

        messages = [msg for msg, _ in selected]
        md_parts: list[str] = []
        for msg in messages:
            label = "👤 用户" if msg.role == "user" else "🤖 Antigravity"
            ts = f" ({msg.created_at[:19].replace('T', ' ')})" if msg.created_at else ""
            header = f"### {label}{ts}"
            tools_line = ""
            if include_tool_names and msg.tool_names:
                tools_line = f"\n> 工具调用: {', '.join(f'`{t}`' for t in msg.tool_names[:12])}"
            md_parts.append(f"{header}{tools_line}\n\n{msg.content}")

        markdown = "\n\n---\n\n".join(md_parts)
        truncated = False
        if max_chars > 0 and len(markdown) > max_chars:
            markdown = (
                "*(前面内容已截断，仅保留最新片段)*\n\n"
                + markdown[-(max_chars - 40) :]
            )
            truncated = True

        return ConversationTranscript(
            conversation_id=summary.conversation_id,
            short_id=summary.short_id,
            title=summary.title,
            status=summary.status,
            modified=summary.modified,
            total_messages=total_messages,
            returned_messages=len(messages),
            truncated=truncated,
            messages=messages,
            markdown=markdown,
        )

    async def send_to_conversation(
        self,
        id_or_prefix: str,
        message: str,
        *,
        workspace_path: Path | None = None,
        model: str | None = None,
        current_conversation_id: str | None = None,
        wait: bool | None = None,
        delivery: Literal["auto", "tmux", "async", "sync"] = "auto",
        tmux_pane: str = "",
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Send a prompt into an existing local `agy` / Antigravity App conversation.

        Delivery modes:
        - `auto` (default, non-blocking when `wait` is False/None): injects directly into the
          target conversation's live tmux pane if found, else spawns a detached background `agy`
          process so long tasks never block or get killed by MCP tool timeouts. If `wait=True`,
          falls back to synchronous blocking execution.
        - `tmux`: inject directly into the target conversation's live tmux pane (non-blocking).
        - `async`: spawn a detached background headless `agy` turn (non-blocking).
        - `sync`: execute synchronously and return the response (best reserved for short queries).
        """
        self._require_send_enabled()
        clean_msg = (message or "").strip()
        if not clean_msg:
            raise FeishuAgentError("message must not be empty.")

        clean_ref = (id_or_prefix or "").strip()
        clean_pane_ref = (tmux_pane or "").strip()
        clean_current = (current_conversation_id or "").strip().lower()

        summary: LocalConversationSummary | None = None
        matched_pane: TmuxAgyPane | None = None

        if clean_ref:
            summary = self.resolve_conversation(clean_ref)
            if clean_current and summary.conversation_id == clean_current:
                raise FeishuAgentError(
                    "Refused: cannot send a recursive message to the currently executing conversation."
                )
            matched_pane = self.find_tmux_pane(
                conversation_id=summary.conversation_id,
                tmux_pane=clean_pane_ref,
            )
        elif clean_pane_ref:
            matched_pane = self.find_tmux_pane(tmux_pane=clean_pane_ref)
            if matched_pane is None:
                raise FeishuAgentError(
                    f"No live `agy` tmux pane matched '{clean_pane_ref}'."
                )
            if clean_current and matched_pane.conversation_id == clean_current:
                raise FeishuAgentError(
                    "Refused: cannot send a recursive message to the currently executing conversation."
                )
            if matched_pane.conversation_id:
                try:
                    summary = self.resolve_conversation(matched_pane.conversation_id)
                except FeishuAgentError:
                    summary = LocalConversationSummary(
                        conversation_id=matched_pane.conversation_id,
                        short_id=matched_pane.conversation_id[:8],
                        title=matched_pane.title or matched_pane.pane_target,
                        tmux_pane=matched_pane.pane_target,
                        tmux_cwd=matched_pane.cwd,
                    )
        else:
            raise FeishuAgentError("conversation_id (or an agy tmux_pane) must not be empty.")

        # Resolve effective delivery strategy
        effective_mode: Literal["tmux", "async", "sync"]
        if delivery in ("tmux", "async", "sync"):
            effective_mode = delivery
        else:
            # delivery == "auto"
            if wait is True:
                effective_mode = "sync"
            elif clean_pane_ref:
                effective_mode = "tmux"
            else:
                cfg_default = self.settings.conversations.default_send_mode
                if cfg_default == "sync" and wait is not False:
                    effective_mode = "sync"
                elif cfg_default == "tmux":
                    effective_mode = "tmux"
                elif cfg_default == "async":
                    effective_mode = "async"
                else:
                    effective_mode = "tmux" if matched_pane is not None else "async"

        started = time.monotonic()
        conv_id = (
            summary.conversation_id
            if summary is not None
            else (matched_pane.conversation_id if matched_pane is not None else "")
        )
        short_id = summary.short_id if summary is not None else conv_id[:8]
        title = summary.title if summary is not None else (matched_pane.title if matched_pane else "")

        if effective_mode == "tmux":
            if matched_pane is None:
                raise FeishuAgentError(
                    f"No live tmux `agy` pane found for conversation '{short_id or clean_pane_ref}'. "
                    "Use delivery='async' (or delivery='auto') to dispatch it asynchronously."
                )
            await self._dispatch_to_tmux_pane(matched_pane, clean_msg)
            return {
                "conversation_id": conv_id,
                "short_id": short_id,
                "title": title,
                "status": "dispatched_tmux",
                "delivery": "tmux",
                "waited": False,
                "tmux_pane": matched_pane.pane_target,
                "tmux_pane_id": matched_pane.pane_id,
                "tmux_cwd": matched_pane.cwd,
                "response": "",
                "duration_seconds": round(time.monotonic() - started, 3),
                "message": (
                    f"Dispatched directly to live tmux pane `{matched_pane.pane_target}` (non-blocking). "
                    "Use `start_feishu_goal` by default to supervise progress until completion "
                    "(or `schedule_feishu_alarm` only if an active `/goal` already occupies this thread "
                    "or the user explicitly asked for a timed alarm)."
                ),
            }

        if not conv_id:
            raise FeishuAgentError(
                "Target conversation UUID could not be resolved for non-tmux delivery."
            )

        ws_path = workspace_path
        if ws_path is None:
            if matched_pane is not None and matched_pane.cwd and Path(matched_pane.cwd).is_dir():
                ws_path = Path(matched_pane.cwd)
            else:
                default_ws = self.settings.get_default_workspace_name()
                ws_path = self.settings.resolve_workspace_path(default_ws)

        if effective_mode == "async":
            pid, log_path = self._dispatch_async_turn(
                conversation_id=conv_id,
                message=clean_msg,
                workspace_path=ws_path,
                model=model,
            )
            return {
                "conversation_id": conv_id,
                "short_id": short_id,
                "title": title,
                "status": "dispatched_async",
                "delivery": "async",
                "waited": False,
                "pid": pid,
                "log_path": str(log_path),
                "response": "",
                "duration_seconds": round(time.monotonic() - started, 3),
                "message": (
                    f"Dispatched asynchronously in a detached background process (PID {pid}). "
                    "The target conversation will run uninterrupted; use `start_feishu_goal` by default "
                    "to supervise progress until completion (or `schedule_feishu_alarm` only if an active "
                    "`/goal` already occupies this thread or the user explicitly asked for a timed alarm)."
                ),
            }

        # effective_mode == "sync"
        runner = self._agy_runner if self._agy_runner is not None else AgyRunner(self.settings)
        sync_timeout = (
            timeout_seconds
            if timeout_seconds is not None and timeout_seconds > 0
            else self.settings.conversations.sync_send_timeout_seconds
        )
        run_kwargs: dict[str, Any] = {
            "prompt": clean_msg,
            "workspace_path": ws_path,
            "conversation_id": conv_id,
            "model": model,
        }
        try:
            sig = inspect.signature(runner.run_turn)
            if "timeout_seconds" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                run_kwargs["timeout_seconds"] = sync_timeout
        except (TypeError, ValueError):
            pass

        result = await runner.run_turn(**run_kwargs)
        return {
            "conversation_id": result.conversation_id or conv_id,
            "short_id": short_id,
            "title": title,
            "status": result.status,
            "delivery": "sync",
            "waited": True,
            "response": result.response,
            "duration_seconds": result.duration_seconds,
        }
