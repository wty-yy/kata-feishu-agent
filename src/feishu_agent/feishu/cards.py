"""Feishu Interactive Card (Schema 2.0) builders for streaming responses, approvals, status, and help."""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime
from typing import Any, Literal

from feishu_agent.agy.runtime_info import (
    AccountUsageEntry,
    AgyAccountInfo,
    AvailableModel,
    ContextSnapshot,
    EffectiveAccountInfo,
    EffectiveModelInfo,
    UsageReport,
    format_bytes,
    format_iso_local,
    format_token_count,
    group_and_sort_models,
    render_progress_bar,
)
from feishu_agent.agy.swarm import SwarmSnapshot, SwarmSummary, format_post_summary
from feishu_agent.config import GroupPolicyConfig, Settings
from feishu_agent.goals import format_duration_cn
from feishu_agent.models import ChatSession, EffectivePermissions, GoalTask, PendingApproval

MAX_CARD_MARKDOWN_CHARS = 24_000
MAX_CARD_JSON_BYTES = 28_000
MAX_WEB_PROMPT_CARD_CHARS = 6_000
DEFAULT_WEB_PROMPT_SOURCE_LABEL = "💻 来自 Agent Monitor"
MAX_WEB_PROMPT_SOURCE_LABEL_CHARS = 80
MAX_CARD_TABLES = 5
MAX_PREVIEW_CHARS = 1_800
MAX_SUMMARY_CHARS = 100

_GOAL_BUTTON_ACTIONS: frozenset[str] = frozenset(
    {"goal_now", "goal_pause", "goal_resume", "goal_stop"}
)
_BYTE_BUDGET_TRUNCATION_NOTICE = "\n\n> ⚠️ 内容超出飞书卡片单条大小限制，已截断显示。"

_OPEN_ID_RE = re.compile(r"^ou_[A-Za-z0-9_-]+$")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_AT_TAG_RE = re.compile(r"<at\b[^>]*>.*?</at>", re.IGNORECASE | re.DOTALL)
_MD_SYMBOL_RE = re.compile(r"[`*_~#>]+")
_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
_SPLIT_PIPE_RE = re.compile(r"(?<!\\)\|")


def _split_md_table_cells(line: str) -> list[str] | None:
    """Split a Markdown pipe-table row into trimmed cells, or return None if not a pipe row."""
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return None
    has_leading = stripped.startswith("|")
    has_trailing = stripped.endswith("|") and not stripped.endswith(r"\|")
    inner = stripped
    if has_leading:
        inner = inner[1:]
    if has_trailing and inner:
        inner = inner[:-1]
    parts = _SPLIT_PIPE_RE.split(inner)
    if not has_leading and not has_trailing and len(parts) < 2:
        return None
    return [part.replace(r"\|", "|").strip() for part in parts]


def _is_md_table_separator(line: str) -> bool:
    """Return True if `line` is a Markdown table delimiter row (e.g. `|---|---|`)."""
    cells = _split_md_table_cells(line)
    if not cells:
        return False
    return all(bool(cell) and _TABLE_SEP_CELL_RE.match(cell) is not None for cell in cells)


def _format_downgraded_table(header_cells: list[str], body_rows: list[list[str]]) -> list[str]:
    """Render an overflow Markdown pipe table as compact, pipe-free bullet lines for Card 2.0."""

    def _clean(cell: str) -> str:
        return cell.replace("|", "｜").strip()

    def _bold_header(cell: str) -> str:
        cleaned = _clean(cell)
        if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
            cleaned = cleaned[2:-2].strip()
        return f"**{cleaned}**" if cleaned else ""

    out: list[str] = []
    headers = [_bold_header(c) for c in header_cells if _clean(c)]
    if headers:
        out.append(" ｜ ".join(headers))
    for row in body_rows:
        cells = [_clean(c) for c in row if _clean(c)]
        if cells:
            out.append("- " + " ｜ ".join(cells))
    return out


def _limit_markdown_tables(text: str, max_tables: int) -> tuple[str, int]:
    """Keep at most `max_tables` Markdown pipe tables in `text`; downgrade extra tables cleanly.

    Respects fenced code blocks (backticks / tildes) so code snippets are never altered.
    Returns `(updated_text, tables_kept)`.
    """
    if not text or "|" not in text:
        return text, 0

    lines = text.splitlines()
    out: list[str] = []
    n = len(lines)
    i = 0
    kept = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    while i < n:
        line = lines[i]
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            out.append(line)
            i += 1
            continue

        if (
            not in_fence
            and i + 1 < n
            and _is_md_table_separator(lines[i + 1])
            and (header_cells := _split_md_table_cells(line)) is not None
        ):
            j = i + 2
            body_rows: list[list[str]] = []
            while j < n:
                body_line = lines[j]
                if not body_line.strip() or _FENCE_LINE_RE.match(body_line):
                    break
                row_cells = _split_md_table_cells(body_line)
                if row_cells is None:
                    break
                body_rows.append(row_cells)
                j += 1

            if kept < max_tables:
                out.extend(lines[i:j])
                kept += 1
            else:
                out.extend(_format_downgraded_table(header_cells, body_rows))
            i = j
            continue

        out.append(line)
        i += 1

    trailing_nl = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + trailing_nl, kept


def downgrade_markdown_tables(text: str, *, max_tables: int = 0) -> str:
    """Convert Markdown pipe tables beyond `max_tables` into readable pipe-free bullet lines."""
    if not text:
        return text
    updated, _ = _limit_markdown_tables(text, max(0, max_tables))
    return updated


def _count_markdown_tables(text: str) -> int:
    """Count Markdown pipe tables outside fenced code blocks in `text`."""
    if not text or "|" not in text:
        return 0
    _, count = _limit_markdown_tables(text, 10_000)
    return count


def count_card_tables(card: dict[str, Any]) -> int:
    """Count total table components (native `table` + Markdown pipe tables) in a Card 2.0 dict."""

    def _walk(node: Any) -> int:
        if isinstance(node, list):
            return sum(_walk(item) for item in node)
        if not isinstance(node, dict):
            return 0
        tag = node.get("tag")
        total = 0
        if tag == "table":
            total += 1
        elif tag == "markdown":
            total += _count_markdown_tables(str(node.get("content") or ""))
        for key in ("elements", "columns"):
            child = node.get(key)
            if isinstance(child, list):
                total += _walk(child)
        header = node.get("header")
        if isinstance(header, dict) and isinstance(header.get("title"), dict):
            total += _walk(header["title"])
        return total

    body = card.get("body")
    if isinstance(body, dict):
        return _walk(body.get("elements") or [])
    return _walk(card.get("elements") or [])


def _enforce_card_table_limit(
    elements: list[dict[str, Any]],
    *,
    max_tables: int = MAX_CARD_TABLES,
) -> list[dict[str, Any]]:
    """Enforce Feishu Card 2.0's card-wide table limit (<=5, ErrCode 11310) across all elements.

    Walks elements in visual pre-order so primary top-level content keeps native Markdown tables
    first, while overflow tables anywhere in the card (including inside `collapsible_panel`s or
    `column_set`s) are automatically downgraded into compact pipe-free Markdown lines.
    """
    remaining = max(0, max_tables)

    def _sanitize_node(node: dict[str, Any]) -> dict[str, Any]:
        nonlocal remaining
        tag = node.get("tag")
        copied = dict(node)
        if tag == "table":
            remaining = max(0, remaining - 1)
            return copied
        if tag == "markdown":
            content = str(copied.get("content") or "")
            if "|" in content:
                sanitized, used = _limit_markdown_tables(content, remaining)
                remaining = max(0, remaining - used)
                copied["content"] = sanitized
            return copied
        if isinstance(copied.get("header"), dict):
            hdr = dict(copied["header"])
            if isinstance(hdr.get("title"), dict):
                hdr["title"] = _sanitize_node(hdr["title"])
            copied["header"] = hdr
        if isinstance(copied.get("elements"), list):
            copied["elements"] = [
                _sanitize_node(child) if isinstance(child, dict) else child
                for child in copied["elements"]
            ]
        if isinstance(copied.get("columns"), list):
            new_cols: list[Any] = []
            for col in copied["columns"]:
                if isinstance(col, dict):
                    col_copy = dict(col)
                    if isinstance(col_copy.get("elements"), list):
                        col_copy["elements"] = [
                            _sanitize_node(child) if isinstance(child, dict) else child
                            for child in col_copy["elements"]
                        ]
                    new_cols.append(col_copy)
                else:
                    new_cols.append(col)
            copied["columns"] = new_cols
        return copied

    return [_sanitize_node(el) if isinstance(el, dict) else el for el in elements]


def is_valid_open_id(open_id: str | None) -> bool:
    """Return True if `open_id` is a valid Feishu open_id safe for `<at>` tags."""
    return bool(open_id and _OPEN_ID_RE.match(open_id.strip()))


def format_card_at_mention(open_id: str | None) -> str:
    """Return Feishu Schema 2.0 card `<at id="..."></at>` markup for a valid open_id, else empty string."""
    if not is_valid_open_id(open_id):
        return ""
    assert open_id is not None
    return f'<at id="{open_id.strip()}"></at>'


def format_card_summary(prefix: str, body: str = "", *, max_chars: int = MAX_SUMMARY_CHARS) -> str:
    """Build a crisp single-line plain-text summary for Feishu `config.summary` push previews."""
    cleaned_body = _AT_TAG_RE.sub("", body or "")
    cleaned_body = _MD_LINK_RE.sub(r"\1", cleaned_body)
    cleaned_body = _MD_SYMBOL_RE.sub(" ", cleaned_body)
    cleaned_body = " ".join(cleaned_body.split())
    head = " ".join((prefix or "").split())
    combined = f"{head}：{cleaned_body}" if (head and cleaned_body) else (head or cleaned_body)
    if len(combined) <= max_chars:
        return combined
    return combined[: max(1, max_chars - 1)].rstrip() + "…"


def card_json_byte_size(card: dict[str, Any]) -> int:
    """Return exact UTF-8 byte length of a Feishu card serialized identically to LarkFeishuClient."""
    return len(json.dumps(card, ensure_ascii=False).encode("utf-8"))


def _close_unclosed_code_fence(text: str) -> str:
    """Return a closing fence line if `text` ends inside an unclosed fenced code block."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines():
        m = _FENCE_LINE_RE.match(line)
        if not m:
            continue
        marker = m.group(1)
        if not in_fence:
            in_fence = True
            fence_char = marker[0]
            fence_len = len(marker)
        elif marker[0] == fence_char and len(marker) >= fence_len:
            in_fence = False
            fence_char = ""
            fence_len = 0
    if in_fence:
        return f"\n{fence_char * fence_len}"
    return ""


def _enforce_card_byte_budget(
    card: dict[str, Any],
    *,
    max_bytes: int = MAX_CARD_JSON_BYTES,
) -> dict[str, Any]:
    """Guarantee serialized UTF-8 JSON payload stays within Feishu's Card 2.0 byte budget.

    Preserves primary assistant replies first by:
    1. Dropping trailing `collapsible_panel`s (oldest history / subagent panels).
    2. Binary-search truncating the longest top-level `markdown` blocks while keeping
       fenced code blocks balanced and footer/button metadata intact.
    """
    if card_json_byte_size(card) <= max_bytes:
        return card

    body = card.get("body")
    if not isinstance(body, dict) or not isinstance(body.get("elements"), list):
        return card

    elements = [copy.deepcopy(el) for el in body["elements"]]
    body["elements"] = elements

    # Pass 1: Drop trailing collapsible_panels (oldest history / extra subagent panels) first.
    dropped_panels = False
    while card_json_byte_size(card) > max_bytes:
        panel_idxs = [
            i for i, el in enumerate(elements)
            if isinstance(el, dict) and el.get("tag") == "collapsible_panel"
        ]
        if not panel_idxs:
            break
        elements.pop(panel_idxs[-1])
        dropped_panels = True

    if dropped_panels and not any(
        isinstance(el, dict) and el.get("tag") == "collapsible_panel" for el in elements
    ):
        # Remove orphaned panel section headers (e.g. `**📚 历史巡检阶段...**`) when all panels dropped.
        cleaned: list[Any] = []
        for el in elements:
            if isinstance(el, dict) and el.get("tag") == "markdown":
                txt = str(el.get("content") or "")
                if txt.startswith(("**📚 历史巡检阶段", "**🤖 子智能体消息")):
                    if cleaned and isinstance(cleaned[-1], dict) and cleaned[-1].get("tag") == "hr":
                        cleaned.pop()
                    continue
            cleaned.append(el)
        elements[:] = cleaned

    if card_json_byte_size(card) <= max_bytes:
        return card

    # Pass 2: Binary-search truncate the longest top-level markdown element(s).
    trimmed_indices: set[int] = set()
    notice = _BYTE_BUDGET_TRUNCATION_NOTICE
    while card_json_byte_size(card) > max_bytes:
        candidates = [
            (len(str(el.get("content") or "").encode("utf-8")), idx)
            for idx, el in enumerate(elements)
            if idx not in trimmed_indices
            and isinstance(el, dict)
            and el.get("tag") == "markdown"
            and len(str(el.get("content") or "")) > len(notice) + 16
        ]
        if not candidates:
            break
        _byte_len, target_idx = max(candidates)
        trimmed_indices.add(target_idx)
        orig_content = str(elements[target_idx].get("content") or "")

        # Fast check if even minimal notice fits; if not, shrink to notice and move to next element.
        elements[target_idx]["content"] = notice.strip()
        if card_json_byte_size(card) > max_bytes:
            continue

        lo, hi = 0, len(orig_content)
        best_text = notice.strip()
        while lo <= hi:
            mid = (lo + hi) // 2
            prefix = orig_content[:mid].rstrip()
            fence_close = _close_unclosed_code_fence(prefix)
            candidate_text = f"{prefix}{fence_close}{notice}" if prefix else notice.strip()
            elements[target_idx]["content"] = candidate_text
            if card_json_byte_size(card) <= max_bytes:
                best_text = candidate_text
                lo = mid + 1
            else:
                hi = mid - 1
        elements[target_idx]["content"] = best_text

    # Pass 3: Extreme safety fallback if non-primary elements still keep total > max_bytes.
    while card_json_byte_size(card) > max_bytes and len(elements) > 1:
        elements.pop()
    if card_json_byte_size(card) > max_bytes and elements:
        first = elements[0]
        if isinstance(first, dict) and first.get("tag") == "markdown":
            raw_txt = str(first.get("content") or "")
            lo, hi = 0, len(raw_txt)
            best = ""
            while lo <= hi:
                mid = (lo + hi) // 2
                first["content"] = raw_txt[:mid]
                if card_json_byte_size(card) <= max_bytes:
                    best = raw_txt[:mid]
                    lo = mid + 1
                else:
                    hi = mid - 1
            first["content"] = best

    return card


def _card_shell(
    *,
    title: str,
    template: str,
    elements: list[dict[str, Any]],
    subtitle: str | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    """Build a strict Feishu Interactive Card JSON 2.0 envelope."""
    header: dict[str, Any] = {
        "template": template,
        "title": {
            "tag": "plain_text",
            "content": title,
        },
    }
    if subtitle:
        header["subtitle"] = {
            "tag": "plain_text",
            "content": subtitle,
        }
    config: dict[str, Any] = {
        "update_multi": True,
        "width_mode": "fill",
    }
    clean_summary = (summary or "").strip()
    if clean_summary:
        config["summary"] = {"content": clean_summary[:MAX_SUMMARY_CHARS]}
    card: dict[str, Any] = {
        "schema": "2.0",
        "config": config,
        "header": header,
        "body": {
            "elements": _enforce_card_table_limit(elements),
        },
    }
    return _enforce_card_byte_budget(card)


def _md(content: str) -> dict[str, Any]:
    return {"tag": "markdown", "content": content}


def _hr() -> dict[str, Any]:
    return {"tag": "hr"}


def _truncate_text(text: str, limit: int, *, notice_template: str | None = None) -> str:
    if len(text) <= limit:
        return text
    notice = (
        notice_template.format(original_len=len(text), limit=limit)
        if notice_template
        else f"\n\n> ⚠️ 内容过长，已截断显示（原始长度 {len(text)} 字符）。"
    )
    keep = max(0, limit - len(notice))
    return text[:keep].rstrip() + notice


def _escape_code_fence(text: str) -> str:
    """Wrap preview content in a safe fenced code block without breaking on inner backticks."""
    fence = "````" if "```" in text else "```"
    cleaned = text.strip() if text else "(空)"
    return f"{fence}\n{cleaned}\n{fence}"


def _format_elapsed_clock(seconds: float) -> str:
    """Format elapsed seconds compactly as `42s`, `2m 08s`, or `1h 05m 12s`."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m {secs:02d}s"


def _format_duration_compact(seconds: float) -> str:
    """Format finished turn duration (`3.2s` under 1 min, `5m 28s` / `1h 02m 15s` at >= 1 min)."""
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    return _format_elapsed_clock(seconds)


def _build_swarm_subagent_panels(
    snapshot: SwarmSnapshot | None,
    *,
    max_workers: int = 6,
    max_posts_per_worker: int = 3,
    max_post_chars: int = 360,
) -> list[dict[str, Any]]:
    """Build native Feishu Schema 2.0 collapsible panels for Swarm sub-agent messages (collapsed by default)."""
    if snapshot is None:
        return []
    workers = [
        m
        for m in snapshot.members
        if m.role != "coordinator" and m.name.lower() != "coordinator"
    ]
    if not workers:
        return []

    posts_by_agent: dict[str, list[Any]] = {}
    for post in snapshot.posts:
        posts_by_agent.setdefault(post.agent, []).append(post)

    state_icon = {"working": "🟢", "waiting": "💤", "stopped": "⏸", "killed": "⏹"}
    panels: list[dict[str, Any]] = []
    for m in workers[:max_workers]:
        icon = state_icon.get(m.state, "•")
        worker_posts = posts_by_agent.get(m.name, [])
        header_bits: list[str] = [f"{icon} **@{m.name}**"]
        if m.compact_model:
            header_bits.append(f"`{m.compact_model}`")
        if m.post_count > 0:
            header_bits.append(f"`{m.post_count}帖`")
        last_clock = m.latest_activity_time or (
            m.last_post_time.split()[-1] if m.last_post_time else ""
        )
        if last_clock:
            header_bits.append(f"`{last_clock}`")
        if m.task_summary:
            short_task = _truncate_text(m.task_summary, 36, notice_template="…")
            header_bits.append(f"— {short_task}")

        body_sections: list[str] = []
        if m.task_summary:
            body_sections.append(f"**职责**：{m.task_summary}")

        last_post_text = ""
        if worker_posts:
            recent_wp = worker_posts[-max_posts_per_worker:]
            post_chunks: list[str] = []
            for wp in recent_wp:
                t_clock = wp.time.split()[-1] if wp.time else ""
                t_bit = f" `{t_clock}`" if t_clock else ""
                to_bit = (
                    " → " + ", ".join(f"`@{t}`" for t in wp.mentions[:3])
                    if wp.mentions
                    else ""
                )
                excerpt = _truncate_text(wp.text.strip(), max_post_chars, notice_template="…")
                last_post_text = wp.text.strip()
                post_chunks.append(f"**`#{wp.seq}`**{t_bit}{to_bit}\n{excerpt}")
            body_sections.append("**留言板发言**\n" + "\n\n".join(post_chunks))

        if m.latest_activity and m.latest_activity.strip() != last_post_text[: len(m.latest_activity.strip())]:
            act_time = f"（`{m.latest_activity_time}`）" if m.latest_activity_time else ""
            body_sections.append(
                f"**最新子对话动态**{act_time}\n"
                + _truncate_text(m.latest_activity.strip(), max_post_chars, notice_template="…")
            )

        if not body_sections:
            body_sections.append("_（该子智能体刚启动，暂无发言输出）_")

        panels.append(
            {
                "tag": "collapsible_panel",
                "expanded": False,
                "border": {"color": "grey", "corner_radius": "6px"},
                "vertical_spacing": "6px",
                "padding": "6px 8px 6px 8px",
                "header": {
                    "title": {
                        "tag": "markdown",
                        "content": " ".join(header_bits),
                    },
                    "vertical_align": "center",
                    "padding": "4px 4px 4px 8px",
                    "icon": {
                        "tag": "standard_icon",
                        "token": "down-small-ccm_outlined",
                        "color": "grey",
                        "size": "16px 16px",
                    },
                    "icon_position": "right",
                    "icon_expanded_angle": -180,
                },
                "elements": [
                    _md(
                        _truncate_text(
                            downgrade_markdown_tables("\n\n".join(body_sections), max_tables=0),
                            2_200,
                        )
                    ),
                ],
            }
        )
    return panels


def sanitize_web_prompt_source_label(source_label: str | None) -> str:
    """Normalize and length-clamp a prompt-echo card header, defaulting to Agent Monitor."""
    cleaned = " ".join((source_label or "").split()).strip()
    if not cleaned:
        return DEFAULT_WEB_PROMPT_SOURCE_LABEL
    if len(cleaned) > MAX_WEB_PROMPT_SOURCE_LABEL_CHARS:
        return cleaned[: MAX_WEB_PROMPT_SOURCE_LABEL_CHARS - 1].rstrip() + "…"
    return cleaned


def build_web_prompt_card(text: str, *, source_label: str | None = None) -> dict[str, Any]:
    """Compact Schema 2.0 card echoing a local/cross-session prompt into the Feishu chat/thread."""
    clean = (text or "").strip() or "(空消息)"
    header_label = sanitize_web_prompt_source_label(source_label)
    body = _truncate_text(
        clean,
        MAX_WEB_PROMPT_CARD_CHARS,
        notice_template=(
            "\n\n> ⚠️ 消息内容过长，已截断显示（原始长度 {original_len} 字符；完整内容已送达 Antigravity）。"
        ),
    )
    return _card_shell(
        title=header_label,
        template="indigo",
        elements=[_md(body)],
        summary=format_card_summary(header_label, clean),
    )


def build_thinking_card(
    workspace: str,
    doc_alias: str,
    prompt_preview: str,
    *,
    account: str | None = None,
    is_swarm: bool = False,
) -> dict[str, Any]:
    """Initial card sent immediately when a user turn starts."""
    preview = _truncate_text(
        prompt_preview.strip() or "(媒体/附件消息)",
        240,
        notice_template="...",
    )
    clean_doc = (doc_alias or "").strip()
    footer_parts: list[str] = []
    if account:
        footer_parts.append(f"账号：`{account}`")
    footer_parts.append(f"工作区：`{workspace}`")
    if clean_doc:
        footer_parts.append(f"默认文档：`{clean_doc}`")
    footer_parts.append("可发送 `/cancel` 中断任务")
    lead = (
        "⏳ **正在启动分布式 Swarm 并规划成员...**"
        if is_swarm
        else "⏳ **正在思考并准备执行...**"
    )
    elements = [
        _md(f"{lead}\n\n> {preview.replace(chr(10), chr(10) + '> ')}"),
        _hr(),
        _md(" ｜ ".join(footer_parts)),
    ]
    return _card_shell(
        title="🐝 Swarm 正在启动..." if is_swarm else "🤖 Antigravity 正在处理",
        subtitle=f"开始于 {datetime.now().strftime('%H:%M:%S')}",
        template="wathet" if is_swarm else "blue",
        elements=elements,
    )


def build_streaming_card(
    workspace: str,
    doc_alias: str,
    content: str,
    status_line: str = "思考中...",
    *,
    progress_lines: list[str] | None = None,
    swarm_section: str | None = None,
    swarm_snapshot: SwarmSnapshot | None = None,
    swarm_id: str | None = None,
    swarm_chat_id: str = "",
    swarm_reply_to: str = "",
    swarm_in_thread: bool = False,
    elapsed_seconds: float | None = None,
    completed_steps: int = 0,
    active_steps: int = 0,
    account: str | None = None,
    updated_at_clock: str | None = None,
    include_snapshot_reply: bool = True,
) -> dict[str, Any]:
    """Intermediate streaming card updated at throttled intervals while agy runs."""
    clean_doc = (doc_alias or "").strip()
    elapsed_int = int(elapsed_seconds) if elapsed_seconds is not None and elapsed_seconds >= 0 else None
    elapsed_str = (
        _format_elapsed_clock(elapsed_seconds)
        if elapsed_seconds is not None and elapsed_int is not None and elapsed_int > 0
        else None
    )
    clock = (updated_at_clock or "").strip() or datetime.now().strftime("%H:%M:%S")
    subtitle = f"已耗时 {elapsed_str} · 更新于 {clock}" if elapsed_str else f"更新于 {clock}"
    body_text = _truncate_text(content.strip(), MAX_CARD_MARKDOWN_CHARS) if content.strip() else ""
    has_swarm = bool((swarm_section and swarm_section.strip()) or swarm_id or swarm_snapshot is not None)
    elements: list[dict[str, Any]] = []

    # Show main conversation reply FIRST so it is never buried beneath a long Swarm roster
    if body_text:
        if has_swarm:
            elements.append(_md(f"**💬 主对话回复**\n\n{body_text}"))
        else:
            elements.append(_md(body_text))
        elements.append(_hr())
    elif (
        include_snapshot_reply
        and has_swarm
        and swarm_snapshot is not None
        and swarm_snapshot.coordinator_latest_reply
    ):
        time_hint = (
            f"（`{swarm_snapshot.coordinator_reply_time}`）"
            if swarm_snapshot.coordinator_reply_time
            else ""
        )
        elements.append(
            _md(
                f"**💬 主对话最新回复**{time_hint}\n\n"
                + _truncate_text(swarm_snapshot.coordinator_latest_reply, 800)
            )
        )
        elements.append(_hr())

    if progress_lines:
        step_stats: list[str] = []
        if active_steps > 0:
            step_stats.append(f"进行中 {active_steps}")
        if completed_steps > 0:
            step_stats.append(f"已完成 {completed_steps}")
        stats_suffix = f"（{' · '.join(step_stats)}）" if step_stats else ""
        progress_md = f"**执行进度**{stats_suffix}\n" + "\n".join(progress_lines)
        elements.append(_md(_truncate_text(progress_md, 4_000)))
        elements.append(_hr())

    if swarm_section and swarm_section.strip():
        elements.append(_md(_truncate_text(swarm_section.strip(), 5_000)))
        sub_panels = _build_swarm_subagent_panels(
            swarm_snapshot,
            max_workers=6,
            max_posts_per_worker=2,
            max_post_chars=280,
        )
        if sub_panels:
            elements.append(_md("**🤖 子智能体消息（点击展开）**"))
            elements.extend(sub_panels)
        elements.append(_hr())

    status_parts = [f"⏳ **{status_line}**"]
    if elapsed_str:
        status_parts.append(f"已耗时 `{elapsed_str}`")
    status_parts.append(f"更新于 `{clock}`")
    if account:
        status_parts.append(f"账号：`{account}`")
    status_parts.append(f"工作区：`{workspace}`")
    if clean_doc:
        status_parts.append(f"文档：`{clean_doc}`")
    status_parts.append("`/cancel` 可中断")
    elements.append(_md(" ｜ ".join(status_parts)))

    if swarm_id:
        elements.append(
            _swarm_action_buttons(
                swarm_id,
                include_refresh=False,
                live_streaming=True,
                chat_id=swarm_chat_id,
                reply_to_message_id=swarm_reply_to,
                reply_in_thread=swarm_in_thread,
            )
        )

    if has_swarm:
        card_title = "🐝 Swarm 分布式协同中..."
    else:
        card_title = "🤖 Antigravity 生成中..." if body_text else "🤖 Antigravity 执行中..."
    return _card_shell(
        title=card_title,
        subtitle=subtitle,
        template="wathet",
        elements=elements,
    )


def build_progress_collapsed_card(
    workspace: str,
    doc_alias: str,
    *,
    duration_seconds: float = 0.0,
    tool_calls_count: int = 0,
    status_note: str = "已完成，结果已发送至下方新卡片",
) -> dict[str, Any]:
    """Compact 1-line grey card used to collapse a temporary progress card when not recalled."""
    _ = (workspace, doc_alias)
    parts = [f"✓ {status_note}"]
    if tool_calls_count > 0:
        parts.append(f"工具 `{tool_calls_count}` 次")
    if duration_seconds > 0:
        parts.append(f"耗时 `{_format_duration_compact(duration_seconds)}`")
    return _card_shell(
        title="✓ 执行进度已收起",
        template="grey",
        elements=[_md(" ｜ ".join(parts))],
        summary=format_card_summary("✓ 执行进度已收起", status_note),
    )


def _queued_steer_button(session_key: str, requester_open_id: str) -> dict[str, Any]:
    """Single Schema 2.0 action button for instant mid-turn steer (`Alt+M` equivalent)."""
    return {
        "tag": "column_set",
        "flex_mode": "none",
        "horizontal_spacing": "small",
        "columns": [
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [
                    {
                        "tag": "button",
                        "width": "fill",
                        "text": {"tag": "plain_text", "content": "⚡ 立刻插话"},
                        "type": "primary",
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": {
                                    "action": "queue_steer",
                                    "session_key": session_key,
                                    "requester_open_id": requester_open_id,
                                },
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _format_queued_preview_lines(messages: list[str], *, max_items: int = 8) -> str:
    """Format queued user message previews concisely for Feishu cards."""
    if not messages:
        return "_（队列为空）_"
    if len(messages) == 1:
        preview = _truncate_text(
            messages[0].strip() or "(媒体/附件消息)",
            200,
            notice_template="...",
        )
        return f"> {preview.replace(chr(10), chr(10) + '> ')}"
    lines: list[str] = []
    for idx, text in enumerate(messages[:max_items], start=1):
        one_line = " ".join((text or "").split()) or "(媒体/附件消息)"
        preview = _truncate_text(one_line, 120, notice_template="...")
        lines.append(f"{idx}. {preview}")
    if len(messages) > max_items:
        lines.append(f"… 以及其余 {len(messages) - max_items} 条")
    return "\n".join(lines)


def build_queued_card(
    messages: list[str],
    *,
    session_key: str,
    requester_open_id: str,
    merge_enabled: bool = True,
) -> dict[str, Any]:
    """Receipt card shown immediately when user messages queue behind an active turn."""
    count = len(messages)
    title = "📥 已加入待执行队列" if count <= 1 else f"📥 已加入待执行队列（共 {count} 条）"
    if merge_enabled:
        hint = (
            "当前任务完成后将自动执行（继续补充会默认合并在下一轮一起发送）。"
            if count <= 1
            else f"当前任务完成后，以上 **{count} 条**消息将合并在下一轮一起发送。"
        )
    else:
        hint = (
            "当前任务完成后将自动执行。"
            if count <= 1
            else f"当前任务完成后将按顺序依次执行（共 **{count} 条**）。"
        )
    elements: list[dict[str, Any]] = [
        _md(f"{_format_queued_preview_lines(messages)}\n\n{hint}"),
        _queued_steer_button(session_key, requester_open_id),
        _hr(),
        _md("提示：`/now <新指令>` 可直接打断并插话 ｜ `/queue` 查看队列 ｜ `/queue clear` 清空"),
    ]
    latest_text = messages[-1] if messages else ""
    return _card_shell(
        title=title,
        template="wathet",
        elements=elements,
        summary=format_card_summary(f"📥 已排队（{count} 条）", latest_text),
    )


def build_queued_resolved_card(
    status: str,
    *,
    count: int = 0,
    detail: str | None = None,
) -> dict[str, Any]:
    """Compact non-interactive card replacing a queued card once steered, started, or cleared."""
    if status == "steering":
        title = "⚡ 已触发立刻插话"
        template = "blue"
        body = detail or (
            f"正在打断当前回合，保留上下文并立刻执行队列中的 **{count} 条**消息…"
            if count > 0
            else "正在打断当前回合并立刻执行插话消息…"
        )
    elif status == "cleared":
        title = "🗑 排队消息已清空"
        template = "grey"
        body = detail or (f"已清空 {count} 条待执行消息。" if count > 0 else "队列已清空。")
    elif status == "started":
        title = "✓ 排队消息已开始执行"
        template = "grey"
        body = detail or (
            f"已将 {count} 条排队消息转入执行。" if count > 0 else "排队消息已转入执行。"
        )
    else:
        title = "✓ 排队消息已处理"
        template = "grey"
        body = detail or "当前队列已无待执行消息。"
    return _card_shell(
        title=title,
        template=template,
        elements=[_md(body)],
        summary=format_card_summary(title, body),
    )


def build_queue_list_card(
    messages: list[str],
    *,
    session_key: str,
    requester_open_id: str,
    merge_enabled: bool = True,
    active_running: bool = False,
) -> dict[str, Any]:
    """Card rendered by `/queue` showing currently queued user messages."""
    mode_label = "合并在下一轮一起发送" if merge_enabled else "逐条依次发送"
    if not messages:
        state_line = "当前有任务正在执行中" if active_running else "当前会话空闲"
        return build_info_card(
            "📥 待执行队列",
            (
                f"{state_line}，队列中暂无待执行消息。\n\n"
                f"- **排队策略**：`{mode_label}`\n"
                "- **自动排队**：任务运行期间直接发消息会自动排队，完成后自动执行\n"
                "- **立刻插话**：发送 `/now <新指令>`（或 `/steer <新指令>`）可直接打断当前回合、保留上下文并立刻改道执行"
            ),
            template="blue",
        )

    count = len(messages)
    elements: list[dict[str, Any]] = [
        _md(
            f"**当前排队消息（共 {count} 条 · 模式：`{mode_label}`）：**\n\n"
            f"{_format_queued_preview_lines(messages, max_items=15)}"
        ),
        _queued_steer_button(session_key, requester_open_id),
        _hr(),
        _md("使用 `/queue clear` 清空队列，或 `/now <新指令>` 直接插话执行。"),
    ]
    return _card_shell(
        title=f"📥 待执行队列（共 {count} 条）",
        template="blue",
        elements=elements,
        summary=format_card_summary(f"📥 待执行队列（{count} 条）", messages[0]),
    )


def _format_reply_quote(prompt_text: str | None, *, max_chars: int = 44) -> str:
    """Format a compact 1-line quote referencing the original prompt when replies interleave."""
    if not prompt_text:
        return ""
    cleaned = _AT_TAG_RE.sub("", prompt_text)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max(1, max_chars - 1)].rstrip() + "…"
    return f"> 💬 回复：「{cleaned}」"


def _swarm_action_buttons(
    swarm_id: str,
    *,
    include_refresh: bool = False,
    include_open_board: bool = False,
    live_streaming: bool = False,
    chat_id: str = "",
    reply_to_message_id: str = "",
    reply_in_thread: bool = False,
) -> dict[str, Any]:
    """Schema 2.0 action buttons for Swarm board refresh / open / collaboration graph."""
    base_val: dict[str, Any] = {
        "swarm_id": swarm_id,
        "chat_id": chat_id,
        "reply_to_message_id": reply_to_message_id,
        "reply_in_thread": bool(reply_in_thread),
    }
    specs: list[tuple[str, str, str]] = []
    if include_refresh:
        specs.append(("🔄 刷新看板", "default", "swarm_refresh"))
    if include_open_board:
        specs.append(("📋 查看看板", "default", "swarm_open_board"))
    specs.append(("📊 显示协作图", "default", "swarm_graph"))

    columns: list[dict[str, Any]] = []
    for label, btn_type, action_name in specs:
        val: dict[str, Any] = {"action": action_name, **base_val}
        if action_name == "swarm_refresh" and live_streaming:
            val["live_streaming"] = True
        columns.append(
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [
                    {
                        "tag": "button",
                        "width": "fill",
                        "text": {"tag": "plain_text", "content": label},
                        "type": btn_type,
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": val,
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "tag": "column_set",
        "flex_mode": "bisect" if len(columns) == 2 else "none",
        "horizontal_spacing": "small",
        "columns": columns,
    }


def build_result_card(
    workspace: str,
    doc_alias: str,
    content: str,
    *,
    duration_seconds: float = 0.0,
    conversation_id: str | None = None,
    model: str | None = None,
    account: str | None = None,
    tool_calls_count: int = 0,
    mention_open_id: str | None = None,
    reply_to_prompt: str | None = None,
    swarm_id: str | None = None,
    swarm_snapshot: SwarmSnapshot | None = None,
    swarm_chat_id: str = "",
    swarm_reply_to: str = "",
    swarm_in_thread: bool = False,
    swarm_status: Literal["completed", "in_progress", "handoff"] = "completed",
    summary_text: str | None = None,
) -> dict[str, Any]:
    """Final response card rendered once the agy turn completes."""
    clean_doc = (doc_alias or "").strip()
    rendered = (
        _truncate_text(
            content.strip(),
            MAX_CARD_MARKDOWN_CHARS,
            notice_template=(
                "\n\n> ⚠️ 回复内容超出飞书卡片单条长度限制，已截断显示"
                "（原始长度 {original_len} 字符，展示前 {limit} 字符）。"
            ),
        )
        if content.strip()
        else "_（本次执行已完成，无文本输出）_"
    )
    quote_line = _format_reply_quote(reply_to_prompt)
    if quote_line:
        rendered = f"{quote_line}\n\n{rendered}"

    meta_parts: list[str] = []
    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        meta_parts.append(at_tag)
    if account:
        meta_parts.append(f"账号：`{account}`")
    meta_parts.append(f"工作区：`{workspace}`")
    if clean_doc:
        meta_parts.append(f"文档：`{clean_doc}`")
    if model:
        meta_parts.append(f"模型：`{model}`")
    if tool_calls_count > 0:
        meta_parts.append(f"工具：`{tool_calls_count}` 次")
    if duration_seconds > 0:
        meta_parts.append(f"耗时：`{_format_duration_compact(duration_seconds)}`")
    if conversation_id:
        short_cid = conversation_id[:12] + ("…" if len(conversation_id) > 12 else "")
        meta_parts.append(f"会话：`{short_cid}`")

    elements: list[dict[str, Any]] = [_md(rendered)]
    working_workers = 0
    if swarm_snapshot is not None:
        working_workers = sum(
            1
            for m in swarm_snapshot.members
            if m.state == "working" and m.role != "coordinator" and m.name != "coordinator"
        )
    if swarm_id:
        if swarm_status == "in_progress":
            worker_hint = (
                f"当前仍有 **{working_workers} 位成员**工作中"
                if working_workers > 0
                else "后台成员仍在执行中"
            )
            elements.append(
                _md(
                    f"> ⏳ **Swarm 仍在后台协同运行中**（{worker_hint}），"
                    "下方实时进度卡将持续刷新；全部完成后会自动发送最终汇总与协作图。"
                )
            )
        sub_panels = _build_swarm_subagent_panels(
            swarm_snapshot,
            max_workers=6,
            max_posts_per_worker=2,
            max_post_chars=300,
        )
        if sub_panels:
            elements.append(_hr())
            elements.append(_md("**🤖 子智能体消息（点击展开）**"))
            elements.extend(sub_panels)
        elements.append(_hr())
        elements.append(
            _swarm_action_buttons(
                swarm_id,
                include_open_board=True,
                chat_id=swarm_chat_id,
                reply_to_message_id=swarm_reply_to,
                reply_in_thread=swarm_in_thread,
            )
        )
    elements.append(_hr())
    elements.append(_md(" ｜ ".join(meta_parts)))
    preview_body = (summary_text or "").strip() or content
    card_subtitle: str | None = None
    if swarm_id:
        if swarm_status == "in_progress":
            card_title = "🐝 Swarm 阶段回复（协同进行中）"
            card_template = "blue"
            card_subtitle = (
                f"后台仍有 {working_workers} 位成员工作中 · 全部完成后将自动发送最终汇报"
                if working_workers > 0
                else "后台协同进行中 · 全部完成后将自动发送最终汇报"
            )
            summary_prefix = "🐝 Swarm 阶段回复（协同中）"
        elif swarm_status == "handoff":
            card_title = "💬 Swarm 阶段记录（已转入下方）"
            card_template = "grey"
            summary_prefix = "💬 Swarm 阶段记录"
        else:
            card_title = "✅ Swarm 协作回复"
            card_template = "green"
            summary_prefix = "✅ Swarm 已回复"
    else:
        card_title = "✅ Antigravity 回复"
        card_template = "green"
        summary_prefix = "✅ Antigravity 已回复"
    return _card_shell(
        title=card_title,
        subtitle=card_subtitle,
        template=card_template,
        elements=elements,
        summary=format_card_summary(summary_prefix, preview_body),
    )


def build_steered_partial_card(
    workspace: str,
    doc_alias: str,
    content: str,
    *,
    duration_seconds: float = 0.0,
    conversation_id: str | None = None,
    model: str | None = None,
    account: str | None = None,
    tool_calls_count: int = 0,
    reply_to_prompt: str | None = None,
) -> dict[str, Any]:
    """Card preserving already-streamed assistant output when a turn is interrupted by `⚡ 立刻插话`."""
    clean_doc = (doc_alias or "").strip()
    rendered = _truncate_text(
        content.strip(),
        MAX_CARD_MARKDOWN_CHARS,
        notice_template=(
            "\n\n> ⚠️ 回复内容超出飞书卡片单条长度限制，已截断显示"
            "（原始长度 {original_len} 字符，展示前 {limit} 字符）。"
        ),
    )
    quote_line = _format_reply_quote(reply_to_prompt)
    if quote_line:
        rendered = f"{quote_line}\n\n{rendered}"

    meta_parts: list[str] = []
    if account:
        meta_parts.append(f"账号：`{account}`")
    meta_parts.append(f"工作区：`{workspace}`")
    if clean_doc:
        meta_parts.append(f"文档：`{clean_doc}`")
    if model:
        meta_parts.append(f"模型：`{model}`")
    if tool_calls_count > 0:
        meta_parts.append(f"工具：`{tool_calls_count}` 次")
    if duration_seconds > 0:
        meta_parts.append(f"耗时：`{_format_duration_compact(duration_seconds)}`")
    if conversation_id:
        short_cid = conversation_id[:12] + ("…" if len(conversation_id) > 12 else "")
        meta_parts.append(f"会话：`{short_cid}`")

    elements: list[dict[str, Any]] = [
        _md(rendered),
        _hr(),
        _md("⚡ *已响应立刻插话并转入新指令执行，以上为中断前已输出内容。*"),
        _md(" ｜ ".join(meta_parts)),
    ]
    return _card_shell(
        title="⚡ 回复已中断（转入插话）",
        template="wathet",
        elements=elements,
        summary=format_card_summary("⚡ 已中断并转入插话", content),
    )


def build_error_card(
    title: str,
    detail: str,
    *,
    mention_open_id: str | None = None,
    reply_to_prompt: str | None = None,
) -> dict[str, Any]:
    """Error or cancellation card."""
    safe_detail = _truncate_text(detail.strip() or "未知错误", 4_000)
    quote_line = _format_reply_quote(reply_to_prompt)
    if quote_line:
        safe_detail = f"{quote_line}\n\n{safe_detail}"
    elements: list[dict[str, Any]] = [_md(safe_detail)]
    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        elements.append(_hr())
        elements.append(_md(f"{at_tag} 请查看以上异常信息。"))
    return _card_shell(
        title=f"❌ {title}",
        template="red",
        elements=elements,
        summary=format_card_summary(f"❌ {title}", detail),
    )


def build_info_card(title: str, content: str, *, template: str = "blue") -> dict[str, Any]:
    """General informational card for slash command replies."""
    safe_content = _truncate_text(content.strip(), MAX_CARD_MARKDOWN_CHARS)
    return _card_shell(
        title=title,
        template=template,
        elements=[_md(safe_content)],
    )


def _format_action_type_label(action_type: str) -> str:
    if action_type == "replace_block":
        return "替换文档块 (replace_block)"
    if action_type == "delete_blocks":
        return "删除文档块 (delete_blocks)"
    if action_type == "move_drive_file":
        return "移动云盘文件/文件夹 (move_drive_file)"
    if action_type == "delete_drive_file":
        return "删除云盘文件/文件夹 (delete_drive_file)"
    if action_type == "delete_sheet_tab":
        return "删除电子表格工作表 (delete_sheet_tab)"
    if action_type == "delete_sheet_dimension":
        return "删除电子表格行/列 (delete_sheet_dimension)"
    return action_type


def build_approval_card(approval: PendingApproval) -> dict[str, Any]:
    """Interactive approval card for high-risk document edits (replace/delete)."""
    action_label = _format_action_type_label(approval.action_type)
    before_text = _truncate_text(approval.preview_before, MAX_PREVIEW_CHARS)
    after_text = _truncate_text(approval.preview_after, MAX_PREVIEW_CHARS)

    elements: list[dict[str, Any]] = [
        _md(
            f"**目标文档**：{approval.doc_label} (`{approval.document_id}`)\n"
            f"**操作类型**：{action_label}\n"
            f"**变更摘要**：{approval.summary}\n"
            f"**审批编号**：`{approval.approval_id}`\n"
            f"**过期时间**：`{approval.expires_at}`"
        ),
        _hr(),
        _md(f"**变更前内容预览：**\n{_escape_code_fence(before_text)}"),
    ]

    if approval.action_type == "replace_block" or approval.preview_after:
        elements.append(_md(f"**变更后内容预览：**\n{_escape_code_fence(after_text)}"))

    elements.append(_hr())
    elements.append(
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "horizontal_spacing": "small",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": "✅ 确认执行"},
                            "type": "primary",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": "approve",
                                        "approval_id": approval.approval_id,
                                    },
                                }
                            ],
                        }
                    ],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": "🚫 取消修改"},
                            "type": "danger",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": "cancel",
                                        "approval_id": approval.approval_id,
                                    },
                                }
                            ],
                        }
                    ],
                },
            ],
        }
    )
    elements.append(
        _md(
            f"💡 **文本兜底命令**：如卡片回调未配置，也可直接回复 "
            f"`/confirm {approval.approval_id}` 确认执行，或 `/cancel {approval.approval_id}` 取消。"
        )
    )

    return _card_shell(
        title="⚠️ 高风险文档修改审批",
        subtitle=f"{approval.doc_label} · {approval.approval_id}",
        template="orange",
        elements=elements,
        summary=format_card_summary("⚠️ 待审批文档修改", f"{approval.doc_label}：{approval.summary}"),
    )


def build_approval_resolved_card(approval: PendingApproval) -> dict[str, Any]:
    """Final approval card replacing interactive buttons with terminal status badge."""
    status_meta: dict[str, tuple[str, str]] = {
        "executed": ("✅ 已执行", "green"),
        "cancelled": ("🚫 已取消", "grey"),
        "expired": ("⏰ 已过期", "yellow"),
        "failed": ("❌ 执行失败", "red"),
        "approved": ("⏳ 执行中", "blue"),
        "pending": ("🕒 待审批", "orange"),
    }
    badge, template = status_meta.get(approval.status, (approval.status, "grey"))
    action_label = _format_action_type_label(approval.action_type)
    result_line = approval.result_message or "无附加说明。"

    elements = [
        _md(
            f"**审批结果**：**{badge}**\n"
            f"**目标文档**：{approval.doc_label} (`{approval.document_id}`)\n"
            f"**操作类型**：{action_label}\n"
            f"**变更摘要**：{approval.summary}\n"
            f"**审批编号**：`{approval.approval_id}`"
        ),
        _hr(),
        _md(f"**执行详情**：{result_line}"),
    ]
    return _card_shell(
        title=f"{badge} · 文档修改审批",
        subtitle=f"{approval.doc_label} · {approval.approval_id}",
        template=template,
        elements=elements,
    )


def build_batch_approval_card(approvals: list[PendingApproval]) -> dict[str, Any]:
    """Single consolidated approval card for >=2 high-risk actions staged in one turn."""
    ids = [a.approval_id for a in approvals]
    lines = [f"本回合共有 **{len(approvals)}** 项待审批操作：\n"]
    for idx, apr in enumerate(approvals[:25], start=1):
        lines.append(
            f"{idx}. **{apr.doc_label}** (`{apr.approval_id}`)\n"
            f"   - {_format_action_type_label(apr.action_type)}：{apr.summary}"
        )
    if len(approvals) > 25:
        lines.append(f"\n… 以及其余 {len(approvals) - 25} 项（发送 `/approvals` 查看全部）。")

    elements: list[dict[str, Any]] = [
        _md(_truncate_text("\n".join(lines), MAX_CARD_MARKDOWN_CHARS - 800)),
        _hr(),
        {
            "tag": "column_set",
            "flex_mode": "bisect",
            "horizontal_spacing": "small",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {
                                "tag": "plain_text",
                                "content": f"✅ 全部确认 ({len(approvals)}项)",
                            },
                            "type": "primary",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": "approve_batch",
                                        "approval_ids": ids,
                                    },
                                }
                            ],
                        }
                    ],
                },
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": "🚫 全部取消"},
                            "type": "danger",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": "cancel_batch",
                                        "approval_ids": ids,
                                    },
                                }
                            ],
                        }
                    ],
                },
            ],
        },
        _md(
            "💡 也可发送 `/confirm all` 批量执行、`/cancel all` 批量取消，或 `/autoapprove move` / `/autoapprove on` 开启免审批。"
        ),
    ]
    return _card_shell(
        title=f"⚠️ 批量操作审批（共 {len(approvals)} 项）",
        subtitle=f"过期时间：{approvals[0].expires_at if approvals else ''}",
        template="orange",
        elements=elements,
        summary=format_card_summary(
            f"⚠️ 批量操作待审批（{len(approvals)} 项）",
            approvals[0].summary if approvals else "",
        ),
    )


def build_batch_approval_resolved_card(
    approvals: list[PendingApproval],
    *,
    in_progress: bool = False,
) -> dict[str, Any]:
    """Consolidated result card for a batch approval operation."""
    if in_progress:
        return _card_shell(
            title=f"⏳ 正在批量处理（共 {len(approvals)} 项）...",
            template="blue",
            elements=[_md("正在按顺序执行您确认的批量操作，完成后本卡片会自动更新最终结果。")],
        )

    executed = sum(1 for a in approvals if a.status == "executed")
    cancelled = sum(1 for a in approvals if a.status == "cancelled")
    failed = sum(1 for a in approvals if a.status in ("failed", "expired"))

    if failed == 0 and executed > 0:
        title = f"✅ 批量执行完成（{executed}/{len(approvals)} 成功）"
        template = "green"
    elif executed == 0 and cancelled > 0 and failed == 0:
        title = f"🚫 已批量取消（{cancelled} 项）"
        template = "grey"
    elif executed > 0:
        title = f"⚠️ 批量执行部分完成（成功 {executed} · 失败/过期 {failed}）"
        template = "orange"
    else:
        title = f"❌ 批量处理未成功（失败/过期 {failed}）"
        template = "red"

    badge_map = {
        "executed": "✅",
        "cancelled": "🚫",
        "failed": "❌",
        "expired": "⏰",
        "pending": "🕒",
        "approved": "⏳",
    }
    lines = [
        f"**汇总**：成功 `{executed}` · 取消 `{cancelled}` · 失败/过期 `{failed}`\n"
    ]
    for idx, apr in enumerate(approvals[:30], start=1):
        b = badge_map.get(apr.status, "•")
        detail = f" — {apr.result_message}" if apr.result_message else ""
        lines.append(f"{idx}. {b} **{apr.doc_label}** (`{apr.approval_id}`){detail}")
    if len(approvals) > 30:
        lines.append(f"\n… 其余 {len(approvals) - 30} 项已省略。")

    return _card_shell(
        title=title,
        template=template,
        elements=[_md(_truncate_text("\n".join(lines), MAX_CARD_MARKDOWN_CHARS))],
    )


def _render_context_metrics_section(snapshot: ContextSnapshot) -> str:
    """Render structured context window, token, turn, and compaction telemetry."""
    lines: list[str] = ["**🧠 上下文详情（Context）**"]

    if snapshot.has_transcript:
        if snapshot.last_context_tokens > 0:
            if snapshot.context_window_tokens and snapshot.window_usage_percent is not None:
                bar = render_progress_bar(snapshot.window_usage_percent, width=10)
                win_str = format_token_count(snapshot.context_window_tokens)
                warn = (
                    " ⚠️ 接近上限，建议 `/compact` 或 `/new`"
                    if snapshot.window_usage_percent >= 75.0
                    else ""
                )
                post_cp = "（已压缩摘要）" if snapshot.compacted_since_last_turn else ""
                lines.append(
                    f"- **当前窗口占用**：`{bar}` **{snapshot.window_usage_percent:.1f}%**"
                    f"（`{format_token_count(snapshot.last_context_tokens)}` / `{win_str}` 参考上限）{post_cp}{warn}"
                )
            else:
                lines.append(
                    f"- **当前窗口占用**：`{format_token_count(snapshot.last_context_tokens)} tokens`"
                )
            hit_part = (
                f"（命中率 `{snapshot.cache_hit_rate:.1f}%`）"
                if snapshot.cache_hit_rate is not None
                else ""
            )
            lines.append(
                f"- **最近一轮 Token**：新增输入 `{format_token_count(snapshot.last_input_tokens)}` · "
                f"缓存读取 `{format_token_count(snapshot.last_cache_read_tokens)}`{hit_part} · "
                f"输出 `{format_token_count(snapshot.last_output_tokens)}`"
            )
            lines.append(
                f"- **累计 Token 消耗**：输入 `{format_token_count(snapshot.total_input_tokens)}` · "
                f"缓存读取 `{format_token_count(snapshot.total_cache_read_tokens)}` · "
                f"输出 `{format_token_count(snapshot.total_output_tokens)}`"
            )
        else:
            lines.append("- **当前窗口占用**：`0 tokens`（尚无模型推理 Token 记录）")

        lines.append(
            f"- **对话轮次与步骤**：用户 `{snapshot.user_turns}` 轮 · "
            f"模型 `{snapshot.assistant_steps}` 步 · "
            f"工具调用 `{snapshot.tool_calls}` 次 · "
            f"总步数 `{snapshot.total_steps}`"
        )
        if snapshot.compaction_count > 0:
            cp_bits: list[str] = []
            if snapshot.last_compaction_at:
                cp_bits.append(f"最近 `{snapshot.last_compaction_at}`")
            if snapshot.last_compaction_tokens > 0 and snapshot.last_compaction_summary_tokens > 0:
                cp_bits.append(
                    f"`{format_token_count(snapshot.last_compaction_tokens)}` → 摘要 `{format_token_count(snapshot.last_compaction_summary_tokens)}`"
                )
            elif snapshot.last_compaction_tokens > 0:
                cp_bits.append(f"压缩前 `{format_token_count(snapshot.last_compaction_tokens)}`")
            cp_detail = f"（{'，'.join(cp_bits)}）" if cp_bits else ""
            lines.append(f"- **上下文压缩**：`{snapshot.compaction_count}` 次{cp_detail}")
        else:
            lines.append("- **上下文压缩**：`0` 次")

        meta_bits: list[str] = []
        if snapshot.title:
            meta_bits.append(f"标题：{snapshot.title}")
        if snapshot.transcript_size_bytes > 0:
            meta_bits.append(f"日志 `{format_bytes(snapshot.transcript_size_bytes)}`")
        if snapshot.created_at and snapshot.last_active_at:
            meta_bits.append(f"活跃 `{snapshot.created_at}` → `{snapshot.last_active_at}`")
        elif snapshot.last_active_at:
            meta_bits.append(f"最近活跃 `{snapshot.last_active_at}`")
        if meta_bits:
            lines.append("- **对话元数据**：" + " ｜ ".join(meta_bits))
    elif snapshot.conversation_id:
        lines.append(
            f"- **当前窗口占用**：已绑定对话 `{snapshot.conversation_id}`（本机暂无 `transcript.jsonl` 记录）"
        )
    else:
        win_hint = (
            f"（参考窗口 `{format_token_count(snapshot.context_window_tokens)}`）"
            if snapshot.context_window_tokens
            else ""
        )
        lines.append(f"- **当前窗口占用**：`0 tokens`{win_hint}（新会话，发送第一条消息后自动记录）")

    return "\n".join(lines)


def _menu_context_fields(
    *,
    session_key: str = "",
    feishu_chat_id: str = "",
    reply_to_message_id: str | None = None,
    reply_in_thread: bool = False,
    requester_open_id: str = "",
    from_menu: bool = False,
    from_p2p: bool = False,
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if session_key:
        fields["session_key"] = session_key
    if feishu_chat_id:
        fields["feishu_chat_id"] = feishu_chat_id
    if reply_to_message_id:
        fields["reply_to_message_id"] = reply_to_message_id
    if reply_in_thread:
        fields["reply_in_thread"] = True
    if requester_open_id:
        fields["requester_open_id"] = requester_open_id
    if from_menu:
        fields["from_menu"] = True
    if from_p2p:
        fields["from_p2p"] = True
    return fields


def append_back_to_menu_button(
    card: dict[str, Any],
    *,
    session_key: str,
    feishu_chat_id: str = "",
    reply_to_message_id: str | None = None,
    reply_in_thread: bool = False,
    requester_open_id: str = "",
    from_p2p: bool = False,
) -> dict[str, Any]:
    """Return a shallow-copied card with a `⬅️ 返回指令面板` button appended at the bottom."""
    elements = list(card.get("body", {}).get("elements", []))
    back_value: dict[str, Any] = {
        "action": "menu_back",
        **_menu_context_fields(
            session_key=session_key,
            feishu_chat_id=feishu_chat_id,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            requester_open_id=requester_open_id,
            from_menu=True,
            from_p2p=from_p2p,
        ),
    }
    elements.append(
        {
            "tag": "column_set",
            "flex_mode": "none",
            "horizontal_spacing": "small",
            "columns": [
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": "⬅️ 返回指令面板"},
                            "type": "default",
                            "behaviors": [{"type": "callback", "value": back_value}],
                        }
                    ],
                }
            ],
        }
    )
    updated = dict(card)
    updated["body"] = {**card.get("body", {}), "elements": elements}
    return updated


def _menu_button_row(
    specs: list[tuple[str, str, str]],
    *,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for label, cmd_key, btn_type in specs:
        columns.append(
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [
                    {
                        "tag": "button",
                        "width": "fill",
                        "text": {"tag": "plain_text", "content": label},
                        "type": btn_type,
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": {
                                    "action": "menu_exec",
                                    "menu_cmd": cmd_key,
                                    **ctx,
                                },
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "tag": "column_set",
        "flex_mode": "bisect" if len(columns) == 2 else "none",
        "horizontal_spacing": "small",
        "columns": columns,
    }


def build_command_menu_card(
    session: ChatSession,
    *,
    effective_account: EffectiveAccountInfo,
    effective_model: EffectiveModelInfo,
    active_running: bool = False,
    queue_count: int = 0,
    pending_approvals_count: int = 0,
    active_goals_count: int = 0,
    feishu_chat_id: str = "",
    reply_to_message_id: str | None = None,
    reply_in_thread: bool = False,
    requester_open_id: str = "",
    is_group: bool = False,
    can_admin: bool = True,
) -> dict[str, Any]:
    """Interactive Schema 2.0 command palette card triggered by `/` (or `/m`, `/?`, `/menu`)."""
    scope_label = "当前话题" if "::thread::" in session.chat_id else "当前会话"
    running_badge = "🟢 运行中" if active_running else "⚪ 空闲"
    status_bits = [
        running_badge,
        f"账号：{effective_account.markdown_label}",
        f"模型：{effective_model.label}",
        f"工作区：`{session.workspace_name}`",
    ]
    if queue_count > 0:
        status_bits.append(f"排队：`{queue_count}` 条")
    if pending_approvals_count > 0:
        status_bits.append(f"待审批：`{pending_approvals_count}` 项")
    if active_goals_count > 0:
        status_bits.append(f"目标/闹钟：`{active_goals_count}` 项")

    show_group_controls = bool(is_group or "::thread::" in session.chat_id)
    ctx = _menu_context_fields(
        session_key=session.chat_id,
        feishu_chat_id=feishu_chat_id or session.chat_id.split("::thread::", 1)[0],
        reply_to_message_id=reply_to_message_id,
        reply_in_thread=reply_in_thread,
        requester_open_id=requester_open_id,
        from_menu=True,
        from_p2p=not show_group_controls,
    )

    queue_label = f"📥 队列 ({queue_count})" if queue_count > 0 else "📥 待执行队列"
    cancel_type = "danger" if active_running else "default"
    goals_label = f"🎯 目标 ({active_goals_count})" if active_goals_count > 0 else "🎯 目标与闹钟"

    if not can_admin:
        elements = [
            _md(f"**{scope_label}**：" + " ｜ ".join(status_bits)),
            _hr(),
            _md(f"**⚡ {scope_label}快捷操作**"),
            _menu_button_row(
                [
                    ("📊 会话状态", "status", "default"),
                    ("🧩 上下文详情", "context", "default"),
                ],
                ctx=ctx,
            ),
            _menu_button_row(
                [
                    (queue_label, "queue", "default"),
                    ("📖 命令帮助", "help", "default"),
                ],
                ctx=ctx,
            ),
            _hr(),
            _md("💡 管理类指令（账号、模型、群配置、成员权限等）仅限管理员使用。"),
        ]
        return _card_shell(
            title="🎛️ 快捷指令面板",
            subtitle=f"{scope_label} · 成员模式",
            template="indigo",
            elements=elements,
            summary=format_card_summary("🎛️ 快捷指令面板", "成员模式"),
        )

    elements: list[dict[str, Any]] = [
        _md(f"**{scope_label}**：" + " ｜ ".join(status_bits)),
        _hr(),
        _md(f"**⚡ {scope_label}快捷操作**"),
        _menu_button_row(
            [
                ("📊 会话状态", "status", "default"),
                ("🧩 上下文详情", "context", "default"),
            ],
            ctx=ctx,
        ),
        _menu_button_row(
            [
                ("👤 切换账号", "account", "default"),
                ("🧠 切换模型", "model", "default"),
            ],
            ctx=ctx,
        ),
        _menu_button_row(
            [
                (queue_label, "queue", "default"),
                ("🗜️ 压缩上下文", "compact", "default"),
            ],
            ctx=ctx,
        ),
        _menu_button_row(
            [
                ("🆕 开启新对话", "new", "default"),
                ("🛑 中断任务", "cancel", cancel_type),
            ],
            ctx=ctx,
        ),
        _hr(),
        _md("**🌐 全局与跨会话工具**"),
        _menu_button_row(
            [
                ("📈 全部配额", "usage_all", "default"),
                (goals_label, "goals", "default"),
            ],
            ctx=ctx,
        ),
        _menu_button_row(
            [
                ("🐝 Swarm 看板", "swarm", "default"),
                ("💬 本机对话", "convs", "default"),
            ],
            ctx=ctx,
        ),
        *(
            [
                _menu_button_row(
                    [
                        ("⚙️ 群配置", "group", "default"),
                        ("🛡️ 成员权限", "role", "default"),
                    ],
                    ctx=ctx,
                ),
                _menu_button_row(
                    [
                        ("📖 命令帮助", "help", "default"),
                    ],
                    ctx=ctx,
                ),
            ]
            if show_group_controls
            else [
                _menu_button_row(
                    [
                        ("⚙️ 群管理 (/group)", "group", "default"),
                        ("📖 命令帮助", "help", "default"),
                    ],
                    ctx=ctx,
                )
            ]
        ),
        _hr(),
        _md(
            "💡 **超短别名**：`/` 面板 · `/s` 状态 · `/a` 账号 · `/u` 配额 · `/c` 上下文 · `/q` 队列\n"
            "示例：`/swarm <任务>` · `/group` 群配置 · `/role` 成员权限 · `/now <插话>`"
        ),
    ]
    return _card_shell(
        title="🎛️ 快捷指令面板",
        subtitle=f"{scope_label} · {effective_account.compact_label}",
        template="indigo",
        elements=elements,
        summary=format_card_summary("🎛️ 快捷指令面板", effective_account.compact_label),
    )


def build_models_card(
    *,
    effective_model: EffectiveModelInfo,
    config_model: str,
    cli_default_model: str | None,
    models: list[AvailableModel],
    fetch_error: str | None = None,
    session_key: str = "",
    requester_open_id: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Card displaying current active model, interactive dropdown selector, and all available `agy models`."""
    header_lines = [
        f"- **当前生效模型**：{effective_model.label}（{effective_model.source}）",
        f"- **config.yaml 配置**：`{config_model}`" if config_model else "- **config.yaml 配置**：_(未覆盖，继承 CLI 默认)_",
        f"- **agy CLI 全局默认**：`{cli_default_model}`" if cli_default_model else "- **agy CLI 全局默认**：_(未在 settings.json 中指定)_",
    ]
    if (
        effective_model.last_turn_model
        and effective_model.model_id
        and effective_model.last_turn_model.lower() != effective_model.model_id.lower()
    ):
        header_lines.append(f"- **最近一轮实际运行**：`{effective_model.last_turn_model}`")

    elements: list[dict[str, Any]] = [_md("\n".join(header_lines)), _hr()]

    if models:
        active_id_low = effective_model.model_id.lower()
        active_disp_low = effective_model.display_name.lower()
        grouped = group_and_sort_models(models)
        list_lines = [f"**可用模型列表（共 `{len(models)}` 个，思考档位由高到低）：**"]
        select_options: list[dict[str, Any]] = [
            {
                "text": {"tag": "plain_text", "content": "↩️ 恢复默认模型"},
                "value": "__default__",
            }
        ]
        matched_initial_option: str | None = None
        idx = 1
        for family, entries in grouped:
            list_lines.append(f"\n**{family}**")
            for tier_label, m in entries:
                is_active = (
                    (active_id_low and m.id.lower() == active_id_low)
                    or (active_disp_low and m.display_name.lower() == active_disp_low)
                )
                badge = " ✅ ***(当前)***" if is_active else ""
                list_lines.append(f"- `[{idx}]` **{tier_label}** — `{m.id}`{badge}")
                if len(select_options) < 50:
                    opt_label = f"[{idx}] {m.display_name or m.id}"
                    select_options.append(
                        {
                            "text": {"tag": "plain_text", "content": opt_label[:64]},
                            "value": m.id,
                        }
                    )
                    if is_active and matched_initial_option is None:
                        matched_initial_option = m.id
                idx += 1

        if session_key and len(select_options) > 1:
            cb_value: dict[str, Any] = {
                "action": "switch_model",
                "session_key": session_key,
                "requester_open_id": requester_open_id,
            }
            if menu_ctx:
                cb_value.update(menu_ctx)
            dropdown: dict[str, Any] = {
                "tag": "select_static",
                "placeholder": {"tag": "plain_text", "content": "🔽 点此下拉直接切换当前对话模型"},
                "width": "fill",
                "options": select_options,
                "behaviors": [{"type": "callback", "value": cb_value}],
            }
            if matched_initial_option:
                dropdown["initial_option"] = matched_initial_option
            elements.append(dropdown)
            elements.append(_hr())

        elements.append(_md(_truncate_text("\n".join(list_lines), MAX_CARD_MARKDOWN_CHARS)))
    elif fetch_error:
        elements.append(
            _md(
                f"⚠️ **获取可用模型列表失败**：{fetch_error}\n\n"
                "仍可直接使用 `/model <模型ID>` 手动指定模型。"
            )
        )
    else:
        elements.append(_md("_(未获取到可用模型列表，可发送 `/model refresh` 重试)_"))

    elements.append(_hr())
    elements.append(
        _md(
            "可直接用上方下拉框切换，或发送 `/model <编号|模型ID>` 切换当前会话模型，`/model default` 恢复默认，`/model refresh` 强制刷新。"
        )
    )
    return _card_shell(
        title="🧠 可用模型与当前配置",
        template="blue",
        elements=elements,
    )


def _account_quick_switch_buttons(
    *,
    accounts: list[AgyAccountInfo],
    active_account_name: str,
    session_key: str,
    requester_open_id: str,
    source_card: str = "accounts",
    scope: str = "session",
    menu_ctx: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build mobile-friendly 2-column Schema 2.0 quick-switch rows for session or global `agy` accounts."""
    if len(accounts) <= 1 or not session_key:
        return []

    rows: list[dict[str, Any]] = []
    visible = accounts[:6]
    for start in range(0, len(visible), 2):
        chunk = visible[start : start + 2]
        columns: list[dict[str, Any]] = []
        for acct in chunk:
            is_current = acct.name.lower() == active_account_name.lower()
            if scope == "global":
                btn_label = (
                    f"⭐ 默认 {acct.name}"
                    if is_current
                    else f"设为默认 {acct.name}"
                )
            else:
                btn_label = (
                    f"✅ {acct.name}"
                    if is_current
                    else f"🔄 切到 {acct.name}"
                )
            cb_val: dict[str, Any] = {
                "action": "switch_account",
                "account": acct.name,
                "scope": scope,
                "session_key": session_key,
                "requester_open_id": requester_open_id,
                "source_card": source_card,
            }
            if menu_ctx:
                cb_val.update(menu_ctx)
            columns.append(
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": btn_label},
                            "type": "primary" if is_current else "default",
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": cb_val,
                                }
                            ],
                        }
                    ],
                }
            )
        rows.append(
            {
                "tag": "column_set",
                "flex_mode": "bisect" if len(columns) == 2 else "none",
                "horizontal_spacing": "small",
                "columns": columns,
            }
        )
    return rows


def build_accounts_card(
    *,
    effective_account: EffectiveAccountInfo,
    accounts: list[AgyAccountInfo],
    config_default_binary: str,
    global_default_override: str | None = None,
    session_key: str = "",
    requester_open_id: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Card listing all local `agy` accounts with 1-tap session and global-default hot-switch buttons."""
    header_lines = [
        f"- **当前对话账号**：{effective_account.markdown_label}（{effective_account.source}）",
        (
            f"- **运行时全局默认**：`{global_default_override}`"
            if global_default_override
            else "- **运行时全局默认**：_(未覆盖，继承 `config.yaml`)_"
        ),
        f"- **config.yaml 默认**：`{config_default_binary}`",
    ]
    elements: list[dict[str, Any]] = [_md("\n".join(header_lines)), _hr()]

    list_lines = [f"**本机可用 `agy` 账号（共 `{len(accounts)}` 个）：**"]
    for idx, acct in enumerate(accounts, start=1):
        is_active = acct.name.lower() == effective_account.name.lower()
        badge = " ✅ ***(当前对话)***" if is_active else ""
        alias_hint = (
            " · 别名：" + "/".join(f"`{a}`" for a in acct.aliases)
            if acct.aliases
            else ""
        )
        list_lines.append(
            f"- `[{idx}]` {acct.markdown_label}{alias_hint}{badge}"
        )
    elements.append(_md("\n".join(list_lines)))

    btn_rows = _account_quick_switch_buttons(
        accounts=accounts,
        active_account_name=effective_account.name,
        session_key=session_key,
        requester_open_id=requester_open_id,
        scope="session",
        menu_ctx=menu_ctx,
    )
    if btn_rows:
        elements.append(_md("**切换当前对话账号：**"))
        elements.extend(btn_rows)

    active_global_name = global_default_override or (
        next((a.name for a in accounts if a.is_config_default), "")
        or config_default_binary
    )
    global_btn_rows = _account_quick_switch_buttons(
        accounts=accounts,
        active_account_name=active_global_name,
        session_key=session_key,
        requester_open_id=requester_open_id,
        scope="global",
        menu_ctx=menu_ctx,
    )
    if global_btn_rows:
        elements.append(_md("**设为全局默认账号（对所有未单独覆盖的新/旧对话生效）：**"))
        elements.extend(global_btn_rows)

    elements.append(_hr())
    elements.append(
        _md(
            "**热切换命令（免重启、保留当前对话上下文）：**\n"
            "- `/account <账号名|编号|标签>`（短别名 `/a`）— 切换**当前对话**使用的账号\n"
            "- `/account default <账号名|编号>` — 切换**全局默认**账号\n"
            "- `/account reset` / `/account default reset` — 恢复继承全局默认 / `config.yaml`\n"
            "- `/usage all`（短别名 `/u all`）— 一键对比全部账号剩余配额"
        )
    )
    return _card_shell(
        title="👤 Antigravity 账号管理与热切换",
        subtitle=f"当前生效：{effective_account.compact_label}",
        template="blue",
        elements=elements,
    )


def build_usage_card(report: UsageReport) -> dict[str, Any]:
    """Card displaying Antigravity account quota usage from `agy usage --json`."""
    elements: list[dict[str, Any]] = []
    if report.groups:
        for idx, grp in enumerate(report.groups):
            if idx > 0:
                elements.append(_hr())
            grp_lines = [f"**{grp.name}**"]
            if grp.description:
                grp_lines.append(f"> {grp.description}")
            for bucket in grp.buckets:
                bar = render_progress_bar(bucket.remaining_fraction * 100.0, width=10)
                pct_exact = bucket.remaining_fraction * 100.0
                pct_text = (
                    f"{bucket.remaining_percent}%"
                    if abs(pct_exact - bucket.remaining_percent) < 0.05
                    else f"{pct_exact:.1f}%"
                )
                reset_part = (
                    f" · 重置：`{bucket.reset_time_local}`"
                    if bucket.reset_time_local
                    else " · 满额无需等待"
                )
                grp_lines.append(
                    f"- **{bucket.name}**：`{bar}` **{pct_text}**{reset_part}"
                )
            elements.append(_md("\n".join(grp_lines)))
    elif report.raw_text:
        elements.append(_md(_escape_code_fence(report.raw_text)))
    else:
        elements.append(_md("_(未返回配额信息)_"))

    if report.description:
        elements.append(_hr())
        elements.append(_md(f"💡 {report.description}"))

    elements.append(_hr())
    elements.append(
        _md("提示：发送 `/usage all` 对比全部账号配额，`/usage <账号>` 查看指定账号，`/account <账号>` 热切换。")
    )

    title = (
        f"📈 Antigravity 配额用量 · {report.account_compact_label}"
        if report.account_compact_label
        else "📈 Antigravity 配额用量"
    )
    return _card_shell(
        title=title,
        subtitle=f"查询时间：{report.fetched_at}" if report.fetched_at else None,
        template="turquoise",
        elements=elements,
    )


def build_all_usage_card(
    entries: list[AccountUsageEntry],
    *,
    effective_account: EffectiveAccountInfo | None = None,
    session_key: str = "",
    requester_open_id: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Card comparing quota usage across all discovered `agy` accounts with 1-tap switch buttons."""
    active_name = effective_account.name.lower() if effective_account is not None else ""
    elements: list[dict[str, Any]] = []
    fetched_at = ""

    for idx, entry in enumerate(entries):
        if idx > 0:
            elements.append(_hr())
        is_current = bool(active_name and entry.account.name.lower() == active_name)
        badge = " ✅ ***(当前对话)***" if is_current else ""
        lines = [f"**👤 {entry.account.markdown_label}**{badge}"]
        if entry.error:
            lines.append(f"- ⚠️ 查询失败：{entry.error}")
        elif entry.report is not None and entry.report.groups:
            if not fetched_at and entry.report.fetched_at:
                fetched_at = entry.report.fetched_at
            for grp in entry.report.groups:
                bucket_bits: list[str] = []
                for bucket in grp.buckets:
                    bar = render_progress_bar(bucket.remaining_fraction * 100.0, width=8)
                    pct_exact = bucket.remaining_fraction * 100.0
                    pct_text = (
                        f"{bucket.remaining_percent}%"
                        if abs(pct_exact - bucket.remaining_percent) < 0.05
                        else f"{pct_exact:.1f}%"
                    )
                    reset_part = f"（重置 `{bucket.reset_time_local}`）" if bucket.reset_time_local else ""
                    bucket_bits.append(f"{bucket.name} `{bar}` **{pct_text}**{reset_part}")
                lines.append(f"- **{grp.name}**：" + " ｜ ".join(bucket_bits))
        elif entry.report is not None and entry.report.raw_text:
            if not fetched_at and entry.report.fetched_at:
                fetched_at = entry.report.fetched_at
            lines.append(_escape_code_fence(entry.report.raw_text))
        else:
            lines.append("- _(未返回配额信息)_")
        elements.append(_md("\n".join(lines)))

    if not elements:
        elements.append(_md("_(未发现可用 `agy` 账号)_"))

    btn_rows = _account_quick_switch_buttons(
        accounts=[e.account for e in entries],
        active_account_name=effective_account.name if effective_account is not None else "",
        session_key=session_key,
        requester_open_id=requester_open_id,
        source_card="usage_all",
        menu_ctx=menu_ctx,
    )
    if btn_rows:
        elements.append(_hr())
        elements.extend(btn_rows)

    elements.append(_hr())
    elements.append(
        _md("提示：点击上方按钮或发送 `/account <账号>` 可立刻热切换当前对话账号，`/account default <账号>` 切换全局默认。")
    )
    return _card_shell(
        title=f"📈 全部 Antigravity 账号配额对比（共 {len(entries)} 个）",
        subtitle=f"查询时间：{fetched_at}" if fetched_at else None,
        template="turquoise",
        elements=elements,
    )


def build_compact_result_card(
    *,
    conversation_id: str,
    before: ContextSnapshot,
    after: ContextSnapshot,
    duration_seconds: float,
    instructions: str = "",
    account: str | None = None,
    mention_open_id: str | None = None,
) -> dict[str, Any]:
    """Card summarizing a completed `/compact` context compaction."""
    before_toks = (
        after.last_compaction_tokens
        if after.compaction_count > before.compaction_count and after.last_compaction_tokens > 0
        else before.last_context_tokens
    )
    after_toks = (
        after.last_compaction_summary_tokens
        if after.compaction_count > before.compaction_count and after.last_compaction_summary_tokens > 0
        else after.last_context_tokens
    )

    lines = [
        f"- **目标对话**：`{conversation_id}`",
    ]
    if account:
        lines.append(f"- **执行账号**：`{account}`")
    if instructions:
        lines.append(f"- **保留重点**：{instructions}")
    summary_body = "上下文已完成压缩"
    if before_toks > 0 and after_toks > 0 and after_toks < before_toks:
        saved_pct = (1.0 - after_toks / before_toks) * 100.0
        lines.append(
            f"- **上下文变化**：`{format_token_count(before_toks)}` → **`{format_token_count(after_toks)}`**"
            f"（减少约 **{saved_pct:.1f}%**）"
        )
        summary_body = f"{format_token_count(before_toks)} → {format_token_count(after_toks)}（减少 {saved_pct:.1f}%）"
    elif after_toks > 0:
        lines.append(f"- **压缩后上下文摘要**：约 `{format_token_count(after_toks)} tokens`")
        summary_body = f"压缩后约 {format_token_count(after_toks)} tokens"
    lines.append(f"- **累计压缩次数**：`{after.compaction_count}` 次")
    if duration_seconds > 0:
        lines.append(f"- **耗时**：`{_format_duration_compact(duration_seconds)}`")

    footer = "后续消息将基于压缩后的精简摘要继续对话；发送 `/context` 或 `/status` 可查看最新占用。"
    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        footer = f"{at_tag} ｜ {footer}"

    return _card_shell(
        title="✅ 上下文压缩完成 (Compact)",
        template="green",
        elements=[
            _md("\n".join(lines)),
            _hr(),
            _md(footer),
        ],
        summary=format_card_summary("✅ 上下文压缩完成", summary_body),
    )


def build_context_card(
    snapshot: ContextSnapshot,
    *,
    external_target: bool = False,
) -> dict[str, Any]:
    """Detailed context inspection card for `/context [对话ID前缀]`."""
    conv_text = f"`{snapshot.conversation_id}`" if snapshot.conversation_id else "（新会话）"
    model_line = f"{snapshot.effective_model.label}（{snapshot.effective_model.source}）"
    if (
        snapshot.effective_model.last_turn_model
        and snapshot.effective_model.model_id
        and snapshot.effective_model.last_turn_model.lower()
        != snapshot.effective_model.model_id.lower()
    ):
        model_line += f" ｜ 最近一轮：`{snapshot.effective_model.last_turn_model}`"

    env_lines = [
        f"- **对话 ID**：{conv_text}（来源：`{snapshot.source}`）",
        f"- **当前模型**：{model_line}",
    ]
    if external_target:
        if snapshot.workspace_uris:
            env_lines.append(
                "- **关联工作区**：" + ", ".join(f"`{u}`" for u in snapshot.workspace_uris[:4])
            )
    else:
        running_badge = "🟢 执行中" if snapshot.active_running else "⚪ 空闲"
        env_lines.extend(
            [
                f"- **运行状态**：{running_badge} ｜ 待审批高风险：`{snapshot.pending_count}` 条",
                f"- **当前账号**：{snapshot.effective_account.markdown_label}（{snapshot.effective_account.source}）",
                f"- **工作区**：`{snapshot.workspace_name}` (`{snapshot.workspace_path}`)",
                f"- **默认云文档**：`{snapshot.doc_alias}`" + (f" (`{snapshot.doc_target}`)" if snapshot.doc_target else "")
                if snapshot.doc_alias
                else "- **默认云文档**：_(未绑定，支持任意授权云文档/云盘)_",
                f"- **沙箱与执行**：`{'开启 (--sandbox)' if snapshot.sandbox else '关闭（本地全文件调试）'}` · "
                f"模式 `{snapshot.mode or 'default'}` · 超时 `{'不限时' if snapshot.timeout_seconds <= 0 else f'{snapshot.timeout_seconds}s'}`"
                + (" · 免确认" if snapshot.dangerously_skip_permissions else "")
                + (" · 全本机读写" if snapshot.allow_all_local_files else "")
                + (f" · 推理强度 `{snapshot.effort}`" if snapshot.effort else ""),
                f"- **MCP / 策略**：MCP `{snapshot.mcp_server_name}` · 免审批 {snapshot.auto_approve_summary}",
            ]
        )

    subtitle = (
        f"本机对话 · {snapshot.short_id}"
        if external_target and snapshot.short_id
        else (
            f"话题独立会话 · {snapshot.chat_id.split('::thread::', 1)[0]}"
            if "::thread::" in snapshot.chat_id
            else f"chat_id: {snapshot.chat_id}"
        )
    )
    return _card_shell(
        title="🧩 会话上下文详情 (Context)",
        subtitle=subtitle,
        template="indigo",
        elements=[
            _md(_render_context_metrics_section(snapshot)),
            _hr(),
            _md("**⚙️ 会话与运行环境**\n" + "\n".join(env_lines)),
            _hr(),
            _md("提示：发送 `/compact [保留重点]` 可压缩当前上下文，`/new` 清空上下文开启新对话，`/context <对话ID前缀>` 查看任意本机对话，`/usage` 查看配额。"),
        ],
    )


def _goal_action_buttons(goal: GoalTask) -> list[dict[str, Any]]:
    """Build mobile-friendly Schema 2.0 action button rows (max 2 cols/row, full-width, zero truncation)."""
    if goal.status == "active":
        row_specs: list[list[tuple[str, str, str]]] = [
            [
                ("🔄 立即巡检", "default", "goal_now"),
                ("⏸ 暂停监督", "default", "goal_pause"),
            ],
            [
                ("🛑 停止目标", "danger", "goal_stop"),
            ],
        ]
    elif goal.status == "paused":
        row_specs = [
            [
                ("▶️ 恢复监督", "default", "goal_resume"),
                ("🛑 停止目标", "danger", "goal_stop"),
            ]
        ]
    else:
        return []

    rows: list[dict[str, Any]] = []
    for specs in row_specs:
        columns: list[dict[str, Any]] = []
        for label, btn_type, action_name in specs:
            columns.append(
                {
                    "tag": "column",
                    "width": "weighted",
                    "weight": 1,
                    "elements": [
                        {
                            "tag": "button",
                            "width": "fill",
                            "text": {"tag": "plain_text", "content": label},
                            "type": btn_type,
                            "behaviors": [
                                {
                                    "type": "callback",
                                    "value": {
                                        "action": action_name,
                                        "goal_id": goal.goal_id,
                                    },
                                }
                            ],
                        }
                    ],
                }
            )
        rows.append(
            {
                "tag": "column_set",
                "flex_mode": "bisect" if len(columns) == 2 else "none",
                "horizontal_spacing": "small",
                "columns": columns,
            }
        )
    return rows


def _is_goal_button_row(element: Any) -> bool:
    """Return True if a Schema 2.0 `column_set` element carries `/goal` action buttons."""
    if not isinstance(element, dict) or element.get("tag") != "column_set":
        return False
    for col in element.get("columns") or []:
        if not isinstance(col, dict):
            continue
        for child in col.get("elements") or []:
            if not isinstance(child, dict) or child.get("tag") != "button":
                continue
            for beh in child.get("behaviors") or []:
                if isinstance(beh, dict):
                    val = beh.get("value")
                    if isinstance(val, dict) and str(val.get("action") or "") in _GOAL_BUTTON_ACTIONS:
                        return True
    return False


def strip_goal_card_buttons(
    card: dict[str, Any],
    *,
    note: str | None = None,
) -> dict[str, Any]:
    """Return a copy of a rendered `/goal` card with interactive action buttons removed.

    Preserves 100% of the card's original report body, tables, links, and metadata while
    ensuring only the latest bottom check-in card retains live control buttons.
    """
    retired = copy.deepcopy(card)
    body = retired.get("body")
    if not isinstance(body, dict) or not isinstance(body.get("elements"), list):
        return retired

    kept = [el for el in body["elements"] if not _is_goal_button_row(el)]
    clean_note = (note or "").strip()
    if clean_note:
        note_md = f"_{clean_note}_"
        if not any(
            isinstance(el, dict) and el.get("tag") == "markdown" and el.get("content") == note_md
            for el in kept
        ):
            kept.append(_md(note_md))
    body["elements"] = kept
    return _enforce_card_byte_budget(retired)


def build_reminder_fired_card(
    goal: GoalTask,
    *,
    mention_open_id: str | None = None,
) -> dict[str, Any]:
    """Direct zero-LLM reminder push card when a `task_kind='reminder'` alarm fires."""
    is_recurring = goal.status == "active" and goal.max_iterations == 0
    meta_parts: list[str] = []
    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        meta_parts.append(at_tag)
    meta_parts.append(f"编号：`{goal.goal_id}`")
    if is_recurring:
        meta_parts.append(
            f"下次提醒：`{format_iso_local(goal.next_run_at)}`（每 {format_duration_cn(goal.interval_seconds)}）"
        )
    else:
        meta_parts.append("单次提醒已送达")

    elements: list[dict[str, Any]] = [
        _md(f"**{goal.goal_prompt}**"),
        _hr(),
        _md(" ｜ ".join(meta_parts)),
    ]
    elements.extend(_goal_action_buttons(goal))
    return _card_shell(
        title="⏰ 定时提醒",
        subtitle=goal.goal_id,
        template="yellow",
        elements=elements,
        summary=format_card_summary("⏰ 定时提醒", goal.goal_prompt),
    )


def _goal_local_clock(ts: str | None) -> str:
    """Convert an ISO-8601 UTC timestamp into a compact local `HH:MM:SS` clock (empty on failure)."""
    raw = (ts or "").strip()
    if not raw:
        return ""
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone().strftime("%H:%M:%S")
    except ValueError:
        return ""


def _goal_phase_label(entry: dict[str, Any]) -> str:
    """Concise status label for one saved `/goal` phase (`🚀 初始状态`, `✅ 第 2 轮`, `🎉 第 3 轮（完成）`...)."""
    try:
        iter_num = int(entry.get("iter") or 0)
    except (TypeError, ValueError):
        iter_num = 0
    outcome = str(entry.get("outcome") or "").strip().lower()
    if iter_num <= 0 or outcome == "startup":
        return "🚀 初始状态"
    if outcome == "complete":
        return f"🎉 第 {iter_num} 轮（完成）"
    if outcome == "blocked":
        return f"⚠️ 第 {iter_num} 轮（暂停）"
    if outcome in ("error", "failed"):
        return f"❌ 第 {iter_num} 轮（异常）"
    return f"✅ 第 {iter_num} 轮"


def _build_goal_history_panels(
    phase_history: list[dict[str, Any]] | None,
    *,
    exclude_iter: int | None = None,
    max_panels: int = 6,
    max_summary_chars: int = 2_200,
) -> list[dict[str, Any]]:
    """Collapse prior completed `/goal` phases into native Card 2.0 `collapsible_panel`s (newest first)."""
    if not phase_history:
        return []
    entries: list[dict[str, Any]] = []
    for entry in phase_history:
        if not isinstance(entry, dict):
            continue
        try:
            iter_num = int(entry.get("iter") or 0)
        except (TypeError, ValueError):
            iter_num = 0
        if exclude_iter is not None and iter_num == exclude_iter:
            continue
        entries.append(entry)
    if not entries:
        return []

    panels: list[dict[str, Any]] = []
    for entry in list(reversed(entries))[:max_panels]:
        raw_summary = str(entry.get("summary") or "").strip()
        summary = downgrade_markdown_tables(raw_summary, max_tables=0) if raw_summary else ""
        header_bits = [f"**{_goal_phase_label(entry)}**"]
        clock = _goal_local_clock(str(entry.get("at") or ""))
        if clock:
            header_bits.append(f"`{clock}`")
        if summary:
            one_line = " ".join(summary.split())
            header_bits.append(_truncate_text(one_line, 36, notice_template="…"))

        meta_bits: list[str] = []
        try:
            duration = float(entry.get("duration_seconds") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        try:
            tool_calls = int(entry.get("tool_calls_count") or 0)
        except (TypeError, ValueError):
            tool_calls = 0
        if duration > 0:
            meta_bits.append(f"耗时 `{_format_duration_compact(duration)}`")
        if tool_calls > 0:
            meta_bits.append(f"工具 `{tool_calls}` 次")
        local_at = format_iso_local(str(entry.get("at") or ""))
        if local_at:
            meta_bits.append(f"时间 `{local_at}`")

        body = _truncate_text(summary, max_summary_chars) if summary else "_（该阶段无文本说明）_"
        if meta_bits:
            body = f"{body}\n\n" + " ｜ ".join(meta_bits)

        panels.append(
            {
                "tag": "collapsible_panel",
                "expanded": False,
                "border": {"color": "grey", "corner_radius": "6px"},
                "vertical_spacing": "6px",
                "padding": "6px 8px 6px 8px",
                "header": {
                    "title": {
                        "tag": "markdown",
                        "content": " · ".join(header_bits),
                    },
                    "vertical_align": "center",
                    "padding": "4px 4px 4px 8px",
                    "icon": {
                        "tag": "standard_icon",
                        "token": "down-small-ccm_outlined",
                        "color": "grey",
                        "size": "16px 16px",
                    },
                    "icon_position": "right",
                    "icon_expanded_angle": -180,
                },
                "elements": [_md(body)],
            }
        )
    return panels


def _goal_history_section(
    goal: GoalTask,
    *,
    exclude_iter: int | None = None,
) -> list[dict[str, Any]]:
    """Return `[hr, title, *collapsed panels]` for a goal's prior phases (empty when none)."""
    panels = _build_goal_history_panels(
        list(getattr(goal, "phase_history", None) or []),
        exclude_iter=exclude_iter,
    )
    if not panels:
        return []
    return [_hr(), _md(f"**📚 历史巡检阶段（{len(panels)}，点击展开）**"), *panels]


def build_goal_checkin_card(
    goal: GoalTask,
    response_text: str,
    *,
    duration_seconds: float = 0.0,
    model: str | None = None,
    account: str | None = None,
    tool_calls_count: int = 0,
    next_interval_seconds: int | None = None,
    mention_open_id: str | None = None,
) -> dict[str, Any]:
    """Persistent `/goal` card (patched in-place every check-in) and `agent_alarm` wake-up result card."""
    is_alarm = goal.task_kind == "agent_alarm"
    is_startup = (
        goal.task_kind == "goal" and goal.status == "active" and goal.iteration_count == 0
    )
    rendered = (
        _truncate_text(response_text.strip(), MAX_CARD_MARKDOWN_CHARS)
        if response_text.strip()
        else (
            "_已开启持续监督，将按计划定时巡检并在对话底部推送最新进展卡片。_"
            if is_startup
            else "_（本轮巡检已完成，无额外文本说明）_"
        )
    )
    goal_preview = _truncate_text(goal.goal_prompt, 120, notice_template="...")

    if goal.status == "completed":
        title = (
            "⏰ 定时任务已完成"
            if is_alarm and goal.max_iterations == 1
            else f"🎉 目标已完成 · 第 {goal.iteration_count} 轮"
        )
        template = "green"
    elif goal.status == "paused":
        title = f"⚠️ 目标已暂停（需关注）· 第 {goal.iteration_count} 轮"
        template = "orange"
    elif goal.status in ("failed", "cancelled"):
        title = f"🛑 {'定时任务' if is_alarm else '目标'}已结束 · 第 {goal.iteration_count} 轮"
        template = "grey"
    elif is_startup:
        title = "🎯 目标监督已启动"
        template = "blue"
    else:
        title = (
            f"⏰ 定时任务播报 #{goal.iteration_count}"
            if is_alarm
            else f"🎯 目标巡检 #{goal.iteration_count}"
        )
        template = "blue"

    meta_parts: list[str] = []
    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        meta_parts.append(at_tag)
    meta_parts.append(f"编号：`{goal.goal_id}`")
    if goal.status == "active":
        next_local = format_iso_local(goal.next_run_at)
        interval_hint = format_duration_cn(next_interval_seconds or goal.interval_seconds)
        if is_startup:
            meta_parts.append(f"下次巡检：`{next_local}`（之后每 {interval_hint}）")
        else:
            meta_parts.append(f"下次执行：`{next_local}`（{interval_hint}后）")
    elif goal.status in ("paused", "cancelled") and goal.last_note:
        reason_label = "暂停原因" if goal.status == "paused" else "结束原因"
        meta_parts.append(f"{reason_label}：{goal.last_note}")
    if account:
        meta_parts.append(f"账号：`{account}`")
    if model:
        meta_parts.append(f"模型：`{model}`")
    if tool_calls_count > 0:
        meta_parts.append(f"工具：`{tool_calls_count}` 次")
    if duration_seconds > 0:
        meta_parts.append(f"耗时：`{_format_duration_compact(duration_seconds)}`")

    prompt_label = "定时任务" if is_alarm else "目标"
    current_label = (
        "**🚀 初始状态**"
        if is_startup
        else (f"**📍 第 {goal.iteration_count} 轮结论**" if goal.task_kind == "goal" else "")
    )
    elements: list[dict[str, Any]] = [
        _md(f"> **{prompt_label}**：{goal_preview}"),
        _hr(),
        _md(f"{current_label}\n\n{rendered}" if current_label else rendered),
        _hr(),
        _md(" ｜ ".join(meta_parts)),
    ]
    if goal.task_kind == "goal":
        elements.extend(_goal_history_section(goal, exclude_iter=goal.iteration_count))
    elements.extend(_goal_action_buttons(goal))

    sub_cycle = (
        "单次定时任务"
        if is_alarm and goal.max_iterations == 1
        else f"默认周期 {format_duration_cn(goal.interval_seconds)}"
    )
    subtitle_parts = [goal.goal_id, sub_cycle]
    updated_clock = _goal_local_clock(goal.last_run_at)
    if updated_clock:
        subtitle_parts.append(f"更新于 {updated_clock}")
    return _card_shell(
        title=title,
        subtitle=" · ".join(subtitle_parts),
        template=template,
        elements=elements,
        summary=format_card_summary(title, response_text or goal.goal_prompt),
    )


def build_goal_running_card(
    goal: GoalTask,
    *,
    next_iter: int,
    content: str = "",
    status_line: str = "正在巡检...",
    progress_lines: list[str] | None = None,
    elapsed_seconds: float | None = None,
    completed_steps: int = 0,
    active_steps: int = 0,
    account: str | None = None,
    workspace: str = "",
    updated_at_clock: str | None = None,
) -> dict[str, Any]:
    """Live in-place state of the persistent `/goal` card while check `#next_iter` is executing.

    The current phase is rendered prominently at the top; all prior completed phases are
    collapsed into `collapsible_panel`s underneath, and the control buttons stay usable.
    """
    elapsed_str = (
        _format_elapsed_clock(elapsed_seconds)
        if elapsed_seconds is not None and int(max(0.0, elapsed_seconds)) > 0
        else None
    )
    clock = (updated_at_clock or "").strip() or datetime.now().strftime("%H:%M:%S")
    subtitle_parts = [goal.goal_id]
    if elapsed_str:
        subtitle_parts.append(f"已耗时 {elapsed_str}")
    subtitle_parts.append(f"更新于 {clock}")

    goal_preview = _truncate_text(goal.goal_prompt, 120, notice_template="...")
    body_text = _truncate_text(content.strip(), MAX_CARD_MARKDOWN_CHARS) if content.strip() else ""
    elements: list[dict[str, Any]] = [
        _md(f"> **目标**：{goal_preview}"),
        _hr(),
    ]
    if body_text:
        elements.append(_md(f"**📍 第 {next_iter} 轮 · 实时输出**\n\n{body_text}"))
    else:
        waiting = f"⏳ **正在执行第 {next_iter} 轮巡检...**"
        last_summary = downgrade_markdown_tables((goal.last_summary or "").strip(), max_tables=0)
        if last_summary:
            prev_label = "初始状态" if goal.iteration_count <= 0 else f"第 {goal.iteration_count} 轮结论"
            preview = _truncate_text(last_summary, 300, notice_template="…")
            waiting += f"\n\n**上次（{prev_label}）**：{preview}"
        elements.append(_md(waiting))
    elements.append(_hr())

    if progress_lines:
        step_stats: list[str] = []
        if active_steps > 0:
            step_stats.append(f"进行中 {active_steps}")
        if completed_steps > 0:
            step_stats.append(f"已完成 {completed_steps}")
        stats_suffix = f"（{' · '.join(step_stats)}）" if step_stats else ""
        progress_md = f"**执行进度**{stats_suffix}\n" + "\n".join(progress_lines)
        elements.append(_md(_truncate_text(progress_md, 4_000)))
        elements.append(_hr())

    status_parts = [f"⏳ **{status_line}**"]
    if elapsed_str:
        status_parts.append(f"已耗时 `{elapsed_str}`")
    status_parts.append(f"更新于 `{clock}`")
    if account:
        status_parts.append(f"账号：`{account}`")
    if workspace:
        status_parts.append(f"工作区：`{workspace}`")
    status_parts.append("`/cancel` 可中断本轮")
    elements.append(_md(" ｜ ".join(status_parts)))

    elements.extend(_goal_history_section(goal))
    elements.extend(_goal_action_buttons(goal))

    title = f"🎯 目标巡检 #{next_iter} · 巡检中"
    return _card_shell(
        title=title,
        subtitle=" · ".join(subtitle_parts),
        template="wathet",
        elements=elements,
        summary=format_card_summary(title, goal.goal_prompt),
    )


def build_goal_list_card(
    goals: list[GoalTask],
    *,
    current_session_key: str,
) -> dict[str, Any]:
    """Card listing active, paused, and recent `/goal` supervision & scheduled alarm tasks."""
    if not goals:
        return build_info_card(
            "🎯 目标监督与定时闹钟 (/goal · /remind)",
            (
                "当前没有任何运行中或待触发的目标/闹钟任务。\n\n"
                "**使用示例：**\n"
                "- `/goal 15m 盯着 gpu-node-a 上 cuda7 的训练，完训后发我结果`\n"
                "- `/remind 30m 提醒我检查实验日志`（或 `/remind 08:30 开组会`）\n"
                "- 直接对机器人说：「20分钟后帮我查一下 GPU 3 空了没，空了告诉我」"
            ),
        )

    badge_map = {
        "active": "🟢 运行中",
        "paused": "⏸ 已暂停",
        "completed": "✅ 已完成",
        "cancelled": "🛑 已停止",
        "failed": "❌ 异常终止",
    }
    kind_map = {
        "goal": "🎯 目标监督",
        "reminder": "⏰ 定时提醒",
        "agent_alarm": "🔔 定时执行",
    }
    lines: list[str] = []
    for g in goals[:15]:
        here = " 📌*(当前会话)*" if g.session_key == current_session_key else ""
        badge = badge_map.get(g.status, g.status)
        kind_label = kind_map.get(g.task_kind, "🎯 目标")
        preview = _truncate_text(g.goal_prompt.replace("\n", " "), 90, notice_template="...")
        detail_bits = [kind_label, f"已执行 `{g.iteration_count}` 次"]
        if g.max_iterations == 1:
            detail_bits.append("单次")
        else:
            detail_bits.append(f"周期 `{format_duration_cn(g.interval_seconds)}`")
        if g.model_override:
            detail_bits.append(f"模型 `{g.model_override}`")
        if g.status == "active" and g.next_run_at:
            detail_bits.append(f"下次 `{format_iso_local(g.next_run_at)}`")
        elif g.status == "paused" and g.last_note:
            detail_bits.append(f"原因：{g.last_note}")
        lines.append(
            f"- {badge} **`{g.goal_id}`**{here}\n"
            f"  {preview}\n"
            f"  {' · '.join(detail_bits)}"
        )

    elements: list[dict[str, Any]] = [
        _md("\n".join(lines)),
        _hr(),
        _md(
            "**快捷操作**：`/goal now` 立刻执行 ｜ `/goal pause` 暂停 ｜ `/goal resume` 恢复 ｜ "
            "`/goal interval 30m` 改周期 ｜ `/goal model he|default` 改巡检模型 ｜ `/goal stop [编号|all]` 停止/取消"
        ),
    ]
    return _card_shell(
        title=f"🎯 目标监督与定时任务（共 {len(goals)} 项）",
        template="blue",
        elements=elements,
    )


def build_status_card(
    session: ChatSession,
    *,
    settings: Settings,
    pending_count: int,
    active_running: bool,
    context_snapshot: ContextSnapshot | None = None,
    effective_model: EffectiveModelInfo | None = None,
    effective_account: EffectiveAccountInfo | None = None,
    active_goal: GoalTask | None = None,
) -> dict[str, Any]:
    """Status card showing current chat session runtime info, active account, real active model, and full context details."""
    ws_entry = settings.workspaces.items.get(session.workspace_name)
    ws_path = str(settings.resolve_workspace_path(session.workspace_name)) if ws_entry else "(未配置)"
    doc_entry = settings.docs.items.get(session.doc_alias) if session.doc_alias else None
    doc_info = (
        f"`{session.doc_alias}` ({doc_entry.description or doc_entry.target})"
        if doc_entry
        else (f"`{session.doc_alias}`" if session.doc_alias else "（未绑定，支持任意授权云文档/云盘）")
    )

    resolved_account = effective_account or (
        context_snapshot.effective_account if context_snapshot is not None else None
    )
    if resolved_account is not None:
        account_display = f"{resolved_account.markdown_label}（{resolved_account.source}）"
    else:
        fallback_acct = session.account_override or settings.agy.binary or "agy"
        acct_note = "（当前会话覆盖）" if session.account_override else "（全局默认）"
        account_display = f"`{fallback_acct}` {acct_note}"

    resolved_model = effective_model or (
        context_snapshot.effective_model if context_snapshot is not None else None
    )
    if resolved_model is not None:
        model_display = f"{resolved_model.label}（{resolved_model.source}）"
        if (
            resolved_model.last_turn_model
            and resolved_model.model_id
            and resolved_model.last_turn_model.lower() != resolved_model.model_id.lower()
        ):
            model_display += f" ｜ 最近一轮：`{resolved_model.last_turn_model}`"
    else:
        fallback_model = session.model_override or settings.agy.model or "(未指定 / CLI 自动选择)"
        model_note = "（当前会话覆盖）" if session.model_override else "（全局默认）"
        model_display = f"`{fallback_model}` {model_note}"

    conv_text = f"`{session.agy_conversation_id}`" if session.agy_conversation_id else "（新会话）"
    running_badge = "🟢 执行中" if active_running else "⚪ 空闲"
    topic_line = ""
    if session.topic_title:
        rename_hint = (
            "（支持 `/rename` 原地改名）"
            if session.topic_root_message_id
            else "（`/rename` 可迁名到新话题）"
        )
        topic_line = f"- **话题名称**：**{session.topic_title}**{rename_hint}\n"

    if session.auto_approve_mode:
        auto_approve_text = f"`{session.auto_approve_mode}`（当前会话覆盖）"
    elif settings.feishu.auto_approve_actions:
        auto_approve_text = f"`{', '.join(settings.feishu.auto_approve_actions)}`（全局默认）"
    else:
        auto_approve_text = "`off`（高风险均需确认）"

    goal_line = ""
    if active_goal is not None:
        g_badge = "🟢 监督中" if active_goal.status == "active" else "⏸ 已暂停"
        g_next = (
            f" · 下次 `{format_iso_local(active_goal.next_run_at)}`"
            if active_goal.status == "active"
            else ""
        )
        goal_line = (
            f"\n- **持续目标 (/goal)**：{g_badge} `{active_goal.goal_id}`"
            f"（第 `{active_goal.iteration_count}` 轮{g_next}）"
        )

    content = (
        f"{topic_line}"
        f"- **运行状态**：{running_badge}\n"
        f"- **当前账号**：{account_display}\n"
        f"- **当前模型**：{model_display}\n"
        f"- **当前工作区**：`{session.workspace_name}` (`{ws_path}`)\n"
        f"- **默认云文档**：{doc_info}\n"
        f"- **当前对话 ID**：{conv_text}\n"
        f"- **沙箱与权限**：`{'开启 (--sandbox)' if settings.agy.sandbox else '关闭（本地全文件调试）'}` · "
        f"模式 `{settings.agy.mode or 'default'}` · 超时 `{'不限时' if settings.agy.timeout_seconds <= 0 else f'{settings.agy.timeout_seconds}s'}`"
        + (" · 免确认" if settings.agy.dangerously_skip_permissions else "")
        + f" · MCP `{settings.agy.mcp_server_name}`\n"
        f"- **免审批策略**：{auto_approve_text}\n"
        f"- **待审批高风险修改**：`{pending_count}` 条"
        f"{goal_line}"
    )
    if "::thread::" in session.chat_id:
        base_chat, thread_root = session.chat_id.split("::thread::", 1)
        subtitle = f"话题独立会话 · {base_chat} / {thread_root[:14]}..."
    else:
        subtitle = f"chat_id: {session.chat_id}"

    elements: list[dict[str, Any]] = [_md(content)]
    if context_snapshot is not None:
        elements.append(_hr())
        elements.append(_md(_render_context_metrics_section(context_snapshot)))
    elements.append(_hr())
    elements.append(
        _md("使用 `/account` 查看/热切换账号，`/model` 查看/切换模型，`/context` 查看上下文明细，`/compact` 压缩上下文，`/usage [all]` 查看配额，`/new` 开启新对话。")
    )
    return _card_shell(
        title="📊 当前会话状态",
        subtitle=subtitle,
        template="indigo",
        elements=elements,
    )


def build_swarm_list_card(
    swarms: list[SwarmSummary],
    *,
    current_conversation_id: str | None = None,
    query: str = "",
) -> dict[str, Any]:
    """Card listing local Antigravity Swarms across CLI and App sessions."""
    if not swarms:
        empty_note = (
            f"未找到匹配 `{query}` 的 Swarm 记录。"
            if query
            else "当前本机尚未发现任何 Swarm 记录。"
        )
        return build_info_card(
            "🐝 Swarm 分布式协作列表",
            (
                f"{empty_note}\n\n"
                "**快速启动：**\n"
                "- `/swarm <任务描述>` — 启动多 Agent 并行协作，实时展示成员分工与留言板，完成后自动发送协作关系图\n"
                "- `/swarm board [ID前缀]` — 查看当前会话或本机指定 Swarm 的分布式看板\n"
                "- `/swarm graph [ID前缀]` — 生成高清分布式协作关系图 PNG\n"
                "- `/swarm posts [ID前缀] [条数]` — 查看留言板详细动态"
            ),
            template="blue",
        )

    status_badge = {
        "active": "🟢 运行中",
        "waiting": "💤 待命中",
        "completed": "✅ 已完成",
    }
    cur_low = (current_conversation_id or "").strip().lower()
    lines: list[str] = []
    for idx, s in enumerate(swarms[:15], start=1):
        badge = status_badge.get(s.status, s.status)
        here = " 📌*(当前会话)*" if cur_low and s.swarm_id == cur_low else ""
        member_bits = f"`{s.member_count}` 成员"
        if s.working_count > 0:
            member_bits += f"（🟢 {s.working_count} 运行中）"
        time_part = f" · 更新 `{s.updated_at}`" if s.updated_at else ""
        lines.append(
            f"{idx}. {badge} **`{s.short_id}`**{here} — {s.title}\n"
            f"   {member_bits} · `{s.total_posts}` 条留言{time_part}"
        )

    title = (
        f"🐝 Swarm 搜索结果：{query}（{len(swarms)} 个）"
        if query
        else f"🐝 本机 Swarm 列表（最近 {len(swarms)} 个）"
    )
    elements: list[dict[str, Any]] = [
        _md(_truncate_text("\n".join(lines), MAX_CARD_MARKDOWN_CHARS - 600)),
        _hr(),
        _md(
            "**快捷命令**：`/swarm <任务>` 启动新 Swarm ｜ `/swarm board <ID前缀>` 查看看板 ｜ "
            "`/swarm graph <ID前缀>` 显示协作图 ｜ `/swarm posts <ID前缀>` 看留言板"
        ),
    ]
    return _card_shell(
        title=title,
        template="indigo",
        elements=elements,
        summary=format_card_summary(title, swarms[0].title),
    )


def build_swarm_board_card(
    snapshot: SwarmSnapshot,
    *,
    chat_id: str = "",
    reply_to_message_id: str = "",
    reply_in_thread: bool = False,
    auto_refreshing: bool = False,
    refreshed_clock: str | None = None,
) -> dict[str, Any]:
    """Rich Feishu distributed Swarm board card (Goal, Threads, Roster, Feed + Actions)."""
    status_meta = {
        "active": ("🟢 并行运行中", "blue"),
        "waiting": ("💤 协同待命中", "indigo"),
        "completed": ("✅ 协作已完成", "green"),
    }
    badge, template = status_meta.get(snapshot.status, (snapshot.status, "blue"))
    live_clock = (
        (refreshed_clock or "").strip() or datetime.now().strftime("%H:%M:%S")
        if auto_refreshing
        else ""
    )
    subtitle_parts = [
        snapshot.short_id,
        f"{len(snapshot.members)} 成员",
        f"{snapshot.total_posts} 留言",
    ]
    if live_clock:
        subtitle_parts.append(f"🔄 更新于 {live_clock}")
    elif snapshot.updated_at:
        subtitle_parts.append(f"更新 {snapshot.updated_at}")
    subtitle = " · ".join(subtitle_parts)

    elements: list[dict[str, Any]] = []
    overview_lines = [f"**状态**：{badge} ｜ **ID**：`{snapshot.short_id}`"]
    if snapshot.goal_title:
        overview_lines.append(f"**阶段目标**：{snapshot.goal_title}")
    if snapshot.goal_line:
        overview_lines.append(f"> {snapshot.goal_line}")
    elements.append(_md("\n".join(overview_lines)))

    # Main coordinator latest visible reply (when available in transcript.jsonl)
    if snapshot.coordinator_latest_reply:
        time_hint = (
            f"（`{snapshot.coordinator_reply_time}`）"
            if snapshot.coordinator_reply_time
            else ""
        )
        elements.append(_hr())
        elements.append(
            _md(
                f"**💬 主对话最新回复**{time_hint}\n"
                + _truncate_text(snapshot.coordinator_latest_reply, 600)
            )
        )

    # Parallel Threads section (`plan.json`)
    member_map = {m.name: m for m in snapshot.members}
    state_icon = {"working": "🟢", "waiting": "💤", "stopped": "⏸", "killed": "⏹"}
    if snapshot.threads:
        th_lines = ["**🧵 并行任务线程（Threads）**"]
        for th in snapshot.threads[:6]:
            chips = []
            for tname in th.tasks:
                mem = member_map.get(tname)
                icon = state_icon.get(mem.state if mem else "waiting", "•")
                chips.append(f"{icon}`@{tname}`")
            chip_str = " ".join(chips)
            goal_hint = f" — {th.goal}" if th.goal else ""
            th_lines.append(f"- **{th.title}**（{chip_str}）{goal_hint}")
        elements.append(_hr())
        elements.append(_md(_truncate_text("\n".join(th_lines), 4_000)))

    # Member Roster section (`members.json`)
    roster_stats: list[str] = []
    if snapshot.working_count > 0:
        roster_stats.append(f"运行中 {snapshot.working_count}")
    if snapshot.waiting_count > 0:
        roster_stats.append(f"待命 {snapshot.waiting_count}")
    if snapshot.killed_count > 0:
        roster_stats.append(f"已结束 {snapshot.killed_count}")
    stat_suffix = f"（{' · '.join(roster_stats)}）" if roster_stats else ""
    roster_lines = [f"**👥 成员花名册{stat_suffix}**"]
    for m in snapshot.members[:15]:
        icon = state_icon.get(m.state, "•")
        tags: list[str] = []
        if m.compact_model:
            tags.append(f"`{m.compact_model}`")
        if m.workspace_mode and m.workspace_mode != "inherit":
            tags.append(f"`ws:{m.workspace_mode}`")
        if m.post_count > 0:
            tags.append(f"`{m.post_count}帖`")
        tag_str = (" " + " ".join(tags)) if tags else ""
        task_str = f" — {m.task_summary}" if m.task_summary else ""
        roster_lines.append(f"- {icon} **@{m.name}**{tag_str}{task_str}")
    if len(snapshot.members) > 15:
        roster_lines.append(f"- _… 以及其余 {len(snapshot.members) - 15} 名已归档成员_")
    elements.append(_hr())
    elements.append(_md(_truncate_text("\n".join(roster_lines), 6_000)))

    # Recent Board Posts (`board.jsonl`)
    if snapshot.posts:
        recent = snapshot.posts[-6:]
        feed_lines = [f"**📋 最新留言板动态（展示最近 {len(recent)} / 共 {snapshot.total_posts} 条）**"]
        for post in recent:
            t_clock = post.time.split()[-1] if post.time else ""
            time_bit = f"`{t_clock}` " if t_clock else ""
            to_bit = (
                " → " + ", ".join(f"`@{t}`" for t in post.mentions[:3])
                if post.mentions
                else ""
            )
            feed_lines.append(
                f"- `#{post.seq}` {time_bit}**@{post.agent}**{to_bit}：{format_post_summary(post)}"
            )
        elements.append(_hr())
        elements.append(_md(_truncate_text("\n".join(feed_lines), 6_000)))

    # Collapsible per-subagent message panels (collapsed by default, tap to expand)
    sub_panels = _build_swarm_subagent_panels(
        snapshot,
        max_workers=8,
        max_posts_per_worker=3,
        max_post_chars=360,
    )
    if sub_panels:
        elements.append(_hr())
        elements.append(_md("**🤖 子智能体消息明细（点击展开）**"))
        elements.extend(sub_panels)

    elements.append(_hr())
    elements.append(
        _swarm_action_buttons(
            snapshot.swarm_id,
            include_refresh=False,
            chat_id=chat_id,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )
    )
    footer_parts = [
        f"命令：`/swarm posts {snapshot.short_id}` 查看详细留言",
        f"`/swarm graph {snapshot.short_id}` 生成协作图",
        "`/swarm list` 查看全部",
    ]
    if auto_refreshing:
        footer_parts.append(f"🔄 自动刷新中（更新于 `{live_clock}`）")
    elements.append(_md(" ｜ ".join(footer_parts)))
    return _card_shell(
        title=f"🐝 {snapshot.title}",
        subtitle=subtitle,
        template=template,
        elements=elements,
        summary=format_card_summary(f"🐝 Swarm 看板：{snapshot.title}", f"{badge} · {len(snapshot.members)}成员 · {snapshot.total_posts}留言"),
    )


def build_swarm_posts_card(
    snapshot: SwarmSnapshot,
    *,
    limit: int = 12,
    chat_id: str = "",
    reply_to_message_id: str = "",
    reply_in_thread: bool = False,
) -> dict[str, Any]:
    """Card showing fuller excerpts of recent posts on a Swarm's shared board."""
    posts = snapshot.posts[-max(1, min(20, limit)) :]
    if not posts:
        body = "_（该 Swarm 留言板暂无帖子）_"
    else:
        chunks: list[str] = []
        for post in posts:
            t_bit = f" · `{post.time}`" if post.time else ""
            to_bit = (
                " → " + ", ".join(f"`@{t}`" for t in post.mentions[:4])
                if post.mentions
                else ""
            )
            excerpt = _truncate_text(post.text.strip(), 500, notice_template="…")
            chunks.append(f"**`#{post.seq}` @{post.agent}**{to_bit}{t_bit}\n{excerpt}")
        body = "\n\n---\n\n".join(chunks)

    elements: list[dict[str, Any]] = [
        _md(_truncate_text(body, MAX_CARD_MARKDOWN_CHARS - 600)),
        _hr(),
        _swarm_action_buttons(
            snapshot.swarm_id,
            include_open_board=True,
            chat_id=chat_id,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        ),
    ]
    return _card_shell(
        title=f"📋 Swarm 留言板：{snapshot.title}",
        subtitle=f"{snapshot.short_id} · 最近 {len(posts)} / 共 {snapshot.total_posts} 条",
        template="blue",
        elements=elements,
        summary=format_card_summary(f"📋 Swarm 留言板：{snapshot.title}", f"共 {snapshot.total_posts} 条"),
    )


def build_topic_root_card(
    title: str,
    *,
    workspace_name: str,
    account_label: str = "",
    model_label: str = "",
    conversation_id: str | None = None,
    mention_open_id: str | None = None,
    migrated: bool = False,
    migrated_goals_count: int = 0,
    forked_from_title: str | None = None,
    forked_from_conversation_id: str | None = None,
    rename_note: str = "",
) -> dict[str, Any]:
    """Bot-owned Schema 2.0 root card for a Feishu Topic so its sidebar title can be updated via PATCH."""
    clean_title = " ".join((title or "").split()).strip() or "未命名话题"
    if len(clean_title) > 80:
        clean_title = clean_title[:79].rstrip() + "…"

    is_fork = bool(forked_from_conversation_id)
    lines: list[str] = [f"- **工作区**：`{workspace_name}`"]
    if account_label:
        lines.append(f"- **账号**：{account_label}")
    if model_label:
        lines.append(f"- **模型**：{model_label}")
    if is_fork:
        src_short = (forked_from_conversation_id or "")[:8]
        src_ref = (
            f"**{forked_from_title}** (`{src_short}`)"
            if forked_from_title
            else f"`{src_short}`"
        )
        new_short = f"`{conversation_id[:8]}`" if conversation_id else "新分支"
        lines.append(
            f"- **分支来源**：{src_ref} → {new_short}（已克隆完整上下文，与原话题互不干扰）"
        )
    elif migrated:
        conv_hint = (
            f"`{conversation_id[:8]}`（完整对话记忆已继承）"
            if conversation_id
            else "（当前会话配置已继承）"
        )
        lines.append(f"- **上下文迁移**：{conv_hint}")
        if migrated_goals_count > 0:
            lines.append(f"- **后台目标/闹钟**：已同步迁移 `{migrated_goals_count}` 项")
    elif conversation_id:
        lines.append(f"- **对话 ID**：`{conversation_id[:8]}`")
    else:
        lines.append("- **模式**：🆕 全新对话（空白上下文）")

    if rename_note:
        lines.append(f"- **更新记录**：{rename_note}")

    at_tag = format_card_at_mention(mention_open_id)
    if at_tag:
        lines.append(f"- **发起人**：{at_tag}")

    if is_fork:
        header_title = f"🌿 {clean_title}"
        subtitle = "分支自已有对话 · 独立演进 · 支持 /rename 原地改名"
        header_template = "turquoise"
    elif migrated:
        header_title = f"📌 {clean_title}"
        subtitle = "已从旧话题迁移上下文 · 支持 /rename 原地改名"
        header_template = "indigo"
    else:
        header_title = f"📌 {clean_title}"
        subtitle = (
            "由 Gemini助手托管 · 支持 /rename 原地改名"
            if conversation_id
            else "由 Gemini助手托管 · 全新对话 · 支持 /rename 原地改名"
        )
        header_template = "indigo"

    return _card_shell(
        title=header_title,
        subtitle=subtitle,
        template=header_template,
        elements=[
            _md("\n".join(lines)),
            _hr(),
            _md("直接在此话题内发消息即可对话；随时发送 `/rename <新标题>` 可原地更新左侧话题名。"),
        ],
        summary=clean_title,
    )


_RBAC_CAP_BUTTONS: tuple[tuple[str, str], ...] = (
    ("can_use_local_files", "本地文件 (files)"),
    ("can_run_commands", "命令执行 (cmd)"),
    ("can_access_feishu_docs", "读文档 (docs)"),
    ("can_write_feishu_docs", "写文档 (docs_write)"),
    ("can_use_local_conversations", "跨会话 (local_conv)"),
    ("can_manage_goals", "Goal (goals)"),
    ("can_use_swarm", "Swarm (swarm)"),
    ("can_admin_commands", "管理指令 (admin_cmd)"),
)

_ROLE_BADGE_LABELS: dict[str, str] = {
    "admin": "⭐ 管理员",
    "trusted_member": "🟢 信任成员",
    "member": "🔵 普通成员",
    "readonly": "👁️ 只读成员",
    "blocked": "🚫 已封禁",
    "none": "⚪ 未授权",
}

_ROLE_SHORT_LABELS: dict[str, str] = {
    "admin": "管理员",
    "trusted_member": "信任成员",
    "member": "普通成员",
    "readonly": "只读",
    "blocked": "封禁",
    "none": "未授权",
}

_ROLE_DISPLAY_NAMES: dict[str, str] = {
    "admin": "管理员",
    "trusted_member": "信任成员",
    "member": "普通成员",
    "readonly": "只读成员",
    "blocked": "已封禁",
    "none": "未授权",
}


def format_role_badge(role: str) -> str:
    """Format an emoji + Chinese badge for a member role."""
    clean = (role or "").strip()
    return _ROLE_BADGE_LABELS.get(clean, f"`{clean}`" if clean else "⚪ 未授权")


def format_role_name(role: str) -> str:
    """Format a clean Chinese role name (without emoji) for summaries and status notes."""
    clean = (role or "").strip()
    return _ROLE_DISPLAY_NAMES.get(clean, clean or "未授权")


def mask_open_id(open_id: str) -> str:
    """Return a short redacted display identifier for an `open_id` in interactive cards."""
    clean = (open_id or "").strip()
    if len(clean) <= 12:
        return clean
    return f"{clean[:7]}…{clean[-4:]}"


def _rbac_button_row(
    buttons: list[tuple[str, dict[str, Any], str]],
) -> dict[str, Any]:
    """Render 1-2 mobile-safe full-width interactive buttons in a Schema 2.0 `column_set`."""
    columns: list[dict[str, Any]] = []
    for label, payload, btn_type in buttons:
        columns.append(
            {
                "tag": "column",
                "width": "weighted",
                "weight": 1,
                "elements": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": label},
                        "type": btn_type,
                        "width": "fill",
                        "size": "small",
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": payload,
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "tag": "column_set",
        "flex_mode": "bisect" if len(columns) == 2 else "none",
        "horizontal_spacing": "small",
        "columns": columns,
    }


def _rbac_base_payload(
    action: str,
    *,
    chat_id: str,
    menu_ctx: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if isinstance(menu_ctx, dict):
        for k in (
            "session_key",
            "feishu_chat_id",
            "reply_to_message_id",
            "reply_in_thread",
            "requester_open_id",
            "from_menu",
            "from_p2p",
        ):
            if k in menu_ctx and menu_ctx[k] is not None:
                payload[k] = menu_ctx[k]
    payload["action"] = action
    if chat_id:
        payload["chat_id"] = chat_id
        payload["target_chat_id"] = chat_id
        payload.setdefault("feishu_chat_id", chat_id)
    if extra:
        payload.update(extra)
    return payload


_FILE_SCOPE_BADGES: dict[str, str] = {
    "none": "🚫 禁读本地",
    "workspace_ro": "👁️ 仅看工作区",
    "workspace_rw": "✏️ 读写工作区",
    "unrestricted": "🔓 不限",
    "": "默认",
}

_SESSION_SCOPE_BADGES: dict[str, str] = {
    "hybrid": "🔀 主对话+子话题 (hybrid)",
    "chat": "💬 仅主对话 (chat)",
    "thread": "🧵 全话题隔离 (thread)",
}


def format_file_scope_badge(file_scope: str) -> str:
    """Format a compact Chinese badge for a group's `file_scope`."""
    return _FILE_SCOPE_BADGES.get((file_scope or "").strip(), f"`{file_scope}`")


def format_session_scope_badge(session_scope: str) -> str:
    """Format a clean Chinese badge for a group's `session_scope`."""
    clean = (session_scope or "").strip().lower()
    return _SESSION_SCOPE_BADGES.get(clean, f"`{clean}`" if clean else _SESSION_SCOPE_BADGES["thread"])


def build_managed_groups_card(
    *,
    groups: list[dict[str, Any]],
    status_note: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cross-group management overview card (Card 2.0) for P2P `/group`."""
    p2p_ctx = dict(menu_ctx or {})
    p2p_ctx["from_p2p"] = True

    header_lines: list[str] = []
    if status_note:
        header_lines.append(f"> {status_note}\n")
    header_lines.append(
        f"共发现 **{len(groups)}** 个已接入或已配置群聊。点击下方按钮可在当前私聊内原地调整任意群的文件访问范围、绑定工作区与成员权限。"
    )

    elements: list[dict[str, Any]] = [_md("\n".join(header_lines))]

    if not groups:
        elements.append(_hr())
        elements.append(
            _md(
                "_暂未发现已加入的飞书群聊。_\n\n"
                "将机器人拉入群聊后刷新即可自动列出，也可直接发送 `/group <oc_chat_id> scope workspace_ro` 预先配置。"
            )
        )
    else:
        max_visible = 10
        for g in groups[:max_visible]:
            cid = str(g.get("chat_id") or "").strip()
            raw_name = str(g.get("name") or "").strip()
            short_cid = f"{cid[:10]}…" if len(cid) > 12 else cid
            display_name = raw_name or short_cid
            scope_badge = format_file_scope_badge(str(g.get("file_scope") or ""))
            session_scope_raw = str(g.get("session_scope") or "").strip()
            session_scope_part = (
                f" ｜ {format_session_scope_badge(session_scope_raw)}"
                if session_scope_raw
                else ""
            )
            ws_name = str(g.get("effective_workspace") or "").strip() or "(未设)"
            custom_paths = [str(p) for p in (g.get("allowed_paths") or []) if str(p).strip()]
            path_part = (
                f"路径 `{custom_paths[0]}`" + (f" +{len(custom_paths) - 1}" if len(custom_paths) > 1 else "")
                if custom_paths
                else f"工作区 `{ws_name}`"
            )
            default_role_key = str(g.get("default_member_role") or "member")
            open_part = (
                f"全员可@（{format_role_badge(default_role_key)}）"
                if g.get("allow_all_members")
                else "仅授权成员"
            )
            cached = int(g.get("cached_messages_count") or 0)
            extra_flags: list[str] = []
            if g.get("file_scope") in ("none", "workspace_ro", "workspace_rw"):
                extra_flags.append(
                    "管理员同受限" if g.get("enforce_scope_for_admins", True) else "管理员豁免"
                )
            if g.get("default_member_can_use_local_files"):
                extra_flags.append("成员可读工作区")
            flag_suffix = f" ｜ {' · '.join(extra_flags)}" if extra_flags else ""

            elements.append(_hr())
            elements.append(
                _md(
                    f"**{display_name}** (`{short_cid}`)\n"
                    f"{scope_badge}{session_scope_part} ｜ {path_part} ｜ {open_part} ｜ 缓存 `{cached}` 条{flag_suffix}"
                )
            )
            elements.append(
                _rbac_button_row(
                    [
                        (
                            "⚙️ 配置该群",
                            _rbac_base_payload(
                                "group_open",
                                chat_id=cid,
                                menu_ctx=p2p_ctx,
                            ),
                            "default",
                        ),
                        (
                            "👥 成员权限",
                            _rbac_base_payload(
                                "role_list",
                                chat_id=cid,
                                menu_ctx=p2p_ctx,
                            ),
                            "default",
                        ),
                    ]
                )
            )
        if len(groups) > max_visible:
            elements.append(_hr())
            elements.append(
                _md(
                    f"_… 其余 {len(groups) - max_visible} 个群可使用 `/group <群名或chat_id>` 或自然语言直接配置_"
                )
            )

    elements.extend(
        [
            _hr(),
            _md(
                "💡 **私聊全权控制台**：可直接自然语言指令（如「把某群限制成只能看指定工作区文件」），"
                "或命令 `/group <群名或ID> scope workspace_ro` · `/group <群名或ID> ws <工作区>` · "
                "`/group <群名或ID> paths <目录>` · `/group <群名或ID> member-files on`"
            ),
        ]
    )
    return _card_shell(
        title="🌐 跨群权限与文件范围管理",
        subtitle=f"共 {len(groups)} 个群 · 私聊管理员控制台",
        template="indigo",
        elements=elements,
        summary=format_card_summary("🌐 跨群权限管理", f"共 {len(groups)} 个群"),
    )


def build_group_policy_card(
    *,
    chat_id: str,
    policy: GroupPolicyConfig,
    effective_session_scope: str,
    effective_require_mention: bool,
    effective_workspace: str,
    cached_messages_count: int = 0,
    global_admins_count: int = 0,
    status_note: str = "",
    menu_ctx: dict[str, Any] | None = None,
    available_workspaces: list[str] | None = None,
    group_name: str = "",
    default_member_can_use_local_files: bool | None = None,
) -> dict[str, Any]:
    """Interactive `/group` policy management card with 1-click file scope, workspace, toggle & role buttons."""
    open_badge = "✅ 全员可 @" if policy.allow_all_members else "🔒 仅授权成员"
    ctx_badge = "✅ 开启" if policy.context_enabled else "⚪ 关闭"
    scope_badge = format_session_scope_badge(effective_session_scope)
    mention_badge = "✅ 必须 @机器人" if effective_require_mention else "⚪ 无需 @"
    group_label = (
        (group_name or "").strip()
        or policy.name.strip()
        or (f"{chat_id[:10]}…" if len(chat_id) > 12 else chat_id)
    )
    file_scope_val = (policy.file_scope or "").strip()
    file_scope_badge = format_file_scope_badge(file_scope_val)
    if file_scope_val == "":
        file_scope_badge = "默认（继承 RBAC，管理员不限）"
    admin_scope_txt = "🛡️ 群内管理员同受限: 开启" if policy.enforce_scope_for_admins else "🔓 群内管理员同受限: 关闭"
    eff_member_files = (
        bool(default_member_can_use_local_files)
        if default_member_can_use_local_files is not None
        else bool(policy.default_member_overrides.can_use_local_files)
    )
    from_p2p = bool((menu_ctx or {}).get("from_p2p"))

    info_lines: list[str] = []
    if status_note:
        info_lines.append(f"> {status_note}\n")
    info_lines.extend(
        [
            f"- **文件访问范围**：{file_scope_badge}（{admin_scope_txt}）",
            f"- **绑定工作区**：`{effective_workspace or '(继承默认)'}`"
            + (
                f"（显式绑定：`{policy.workspace}`）"
                if policy.workspace
                else "（继承全局默认）"
            ),
            *(
                [
                    "- **自定义允许路径**："
                    + "、".join(f"`{p}`" for p in policy.allowed_paths[:4])
                    + (f" 等共 {len(policy.allowed_paths)} 个" if len(policy.allowed_paths) > 4 else "")
                    + "（覆盖默认工作区，可用 `/group paths clear` 清除）"
                ]
                if policy.allowed_paths
                else []
            ),
            f"- **全员访问**：{open_badge}（默认角色：{format_role_badge(policy.default_member_role)}"
            + (
                f" · 默认成员可读工作区：`{'开启' if eff_member_files else '关闭'}`"
                if file_scope_val in ("workspace_ro", "workspace_rw")
                else ""
            )
            + "）",
            f"- **群上下文记忆**：{ctx_badge}（已缓存 `{cached_messages_count}` 条，最多注入 `{policy.context_max_messages}` 条 / `{policy.context_max_chars}` 字符）",
            f"- **会话范围**：{scope_badge}",
            f"- **触发方式**：{mention_badge}",
            f"- **成员概览**：全局管理员 `{global_admins_count}` · 群管理员 `{len(policy.admins)}` · 已配成员 `{len(policy.members)}` · 已封禁 `{len(policy.blocked_open_ids)}`",
        ]
    )

    scope_toggle_buttons: list[tuple[str, dict[str, Any], str]] = [
        (
            "🛡️ 群内管理员同受限: 开启"
            if policy.enforce_scope_for_admins
            else "🛡️ 群内管理员同受限: 关闭",
            _rbac_base_payload(
                "group_toggle",
                chat_id=chat_id,
                menu_ctx=menu_ctx,
                extra={"field": "enforce_scope_for_admins"},
            ),
            "primary" if policy.enforce_scope_for_admins else "default",
        )
    ]
    if file_scope_val in ("workspace_ro", "workspace_rw"):
        scope_toggle_buttons.append(
            (
                "📂 默认成员可读工作区: 开启"
                if eff_member_files
                else "📂 默认成员可读工作区: 关闭",
                _rbac_base_payload(
                    "group_toggle",
                    chat_id=chat_id,
                    menu_ctx=menu_ctx,
                    extra={"field": "default_member_can_use_local_files"},
                ),
                "primary" if eff_member_files else "default",
            )
        )

    elements: list[dict[str, Any]] = [
        _md("\n".join(info_lines)),
        _hr(),
        _md("**📁 本群文件访问范围 (`file_scope`)**"),
        _rbac_button_row(
            [
                (
                    f"{'✅ ' if file_scope_val == 'none' else ''}🚫 禁读",
                    _rbac_base_payload(
                        "group_file_scope",
                        chat_id=chat_id,
                        menu_ctx=menu_ctx,
                        extra={"file_scope": "none"},
                    ),
                    "primary" if file_scope_val == "none" else "default",
                ),
                (
                    f"{'✅ ' if file_scope_val == 'workspace_ro' else ''}👁️ 仅看工作区",
                    _rbac_base_payload(
                        "group_file_scope",
                        chat_id=chat_id,
                        menu_ctx=menu_ctx,
                        extra={"file_scope": "workspace_ro"},
                    ),
                    "primary" if file_scope_val == "workspace_ro" else "default",
                ),
            ]
        ),
        _rbac_button_row(
            [
                (
                    f"{'✅ ' if file_scope_val == 'workspace_rw' else ''}✏️ 读写工作区",
                    _rbac_base_payload(
                        "group_file_scope",
                        chat_id=chat_id,
                        menu_ctx=menu_ctx,
                        extra={"file_scope": "workspace_rw"},
                    ),
                    "primary" if file_scope_val == "workspace_rw" else "default",
                ),
                (
                    f"{'✅ ' if file_scope_val == 'unrestricted' else ''}🔓 不限",
                    _rbac_base_payload(
                        "group_file_scope",
                        chat_id=chat_id,
                        menu_ctx=menu_ctx,
                        extra={"file_scope": "unrestricted"},
                    ),
                    "primary" if file_scope_val == "unrestricted" else "default",
                ),
            ]
        ),
        _rbac_button_row(scope_toggle_buttons),
    ]

    ws_list = [str(w).strip() for w in (available_workspaces or []) if str(w).strip()]
    if ws_list:
        elements.append(_hr())
        elements.append(_md("**🗂️ 绑定工作区 (`workspace`)**"))
        active_ws = policy.workspace or effective_workspace
        for idx in range(0, min(len(ws_list), 8), 2):
            pair = ws_list[idx : idx + 2]
            ws_specs: list[tuple[str, dict[str, Any], str]] = []
            for ws_name in pair:
                is_active = ws_name == active_ws
                ws_specs.append(
                    (
                        f"{'✅ ' if is_active else '📁 '}{ws_name}",
                        _rbac_base_payload(
                            "group_workspace",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"workspace": ws_name},
                        ),
                        "primary" if is_active else "default",
                    )
                )
            elements.append(_rbac_button_row(ws_specs))

    elements.extend(
        [
            _hr(),
            _md("**💬 会话模式 (`session_scope`)**"),
            _rbac_button_row(
                [
                    (
                        f"{'✅ ' if effective_session_scope == 'hybrid' else ''}🔀 主对话+子话题",
                        _rbac_base_payload(
                            "group_session_scope",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"scope": "hybrid"},
                        ),
                        "primary" if effective_session_scope == "hybrid" else "default",
                    ),
                ]
            ),
            _rbac_button_row(
                [
                    (
                        f"{'✅ ' if effective_session_scope == 'chat' else ''}💬 仅主对话",
                        _rbac_base_payload(
                            "group_session_scope",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"scope": "chat"},
                        ),
                        "primary" if effective_session_scope == "chat" else "default",
                    ),
                    (
                        f"{'✅ ' if effective_session_scope == 'thread' else ''}🧵 全话题隔离",
                        _rbac_base_payload(
                            "group_session_scope",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"scope": "thread"},
                        ),
                        "primary" if effective_session_scope == "thread" else "default",
                    ),
                ]
            ),
            _hr(),
            _md("**⚡ 群策略快捷开关**"),
            _rbac_button_row(
                [
                    (
                        "🌐 全员可@：已开" if policy.allow_all_members else "🔒 全员可@：已关",
                        _rbac_base_payload(
                            "group_toggle",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"field": "allow_all_members"},
                        ),
                        "primary" if policy.allow_all_members else "default",
                    ),
                    (
                        "🧠 群上下文：已开" if policy.context_enabled else "⚪ 群上下文：已关",
                        _rbac_base_payload(
                            "group_toggle",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"field": "context_enabled"},
                        ),
                        "primary" if policy.context_enabled else "default",
                    ),
                ]
            ),
            _rbac_button_row(
                [
                    (
                        "🔔 必须@机器人：开" if effective_require_mention else "🔕 必须@机器人：关",
                        _rbac_base_payload(
                            "group_toggle",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"field": "require_mention"},
                        ),
                        "primary" if effective_require_mention else "default",
                    ),
                ]
            ),
            _hr(),
            _md("**🎭 新成员默认角色（全员开放时生效）**"),
            _rbac_button_row(
                [
                    (
                        f"{'✅ ' if policy.default_member_role == 'member' else ''}{_ROLE_BADGE_LABELS['member']}",
                        _rbac_base_payload(
                            "group_default_role",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"role": "member"},
                        ),
                        "primary" if policy.default_member_role == "member" else "default",
                    ),
                    (
                        f"{'✅ ' if policy.default_member_role == 'trusted_member' else ''}{_ROLE_BADGE_LABELS['trusted_member']}",
                        _rbac_base_payload(
                            "group_default_role",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"role": "trusted_member"},
                        ),
                        "primary" if policy.default_member_role == "trusted_member" else "default",
                    ),
                ]
            ),
            _rbac_button_row(
                [
                    (
                        f"{'✅ ' if policy.default_member_role == 'readonly' else ''}{_ROLE_BADGE_LABELS['readonly']}",
                        _rbac_base_payload(
                            "group_default_role",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"role": "readonly"},
                        ),
                        "primary" if policy.default_member_role == "readonly" else "default",
                    ),
                    (
                        f"{'✅ ' if policy.default_member_role == 'admin' else ''}{_ROLE_BADGE_LABELS['admin']}",
                        _rbac_base_payload(
                            "group_default_role",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"role": "admin"},
                        ),
                        "primary" if policy.default_member_role == "admin" else "default",
                    ),
                ]
            ),
            _hr(),
            _rbac_button_row(
                [
                    (
                        "👥 配置群成员权限 (/role)",
                        _rbac_base_payload(
                            "role_list",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                        ),
                        "default",
                    ),
                    *(
                        [
                            (
                                "↩️ 返回群列表",
                                _rbac_base_payload(
                                    "group_list",
                                    chat_id="",
                                    menu_ctx=menu_ctx,
                                ),
                                "default",
                            )
                        ]
                        if from_p2p
                        else []
                    ),
                ]
            ),
            _md(
                "💡 命令行：`/group scope hybrid|chat|thread` · "
                "`/group scope none|workspace_ro|workspace_rw|unrestricted|inherit` · "
                "`/group ws <工作区|clear>` · `/group paths <目录|clear>` · "
                "`/group admin-scope on|off` · `/group member-files on|off`"
            ),
        ]
    )
    return _card_shell(
        title="⚙️ 群组策略配置",
        subtitle=f"{group_label} · 仅管理员可修改",
        template="indigo",
        elements=elements,
        summary=format_card_summary("⚙️ 群组策略配置", group_label),
    )


def build_group_members_card(
    *,
    chat_id: str,
    policy: GroupPolicyConfig,
    effective_session_scope: str,
    cached_messages_count: int = 0,
    member_rows: list[dict[str, Any]],
    status_note: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Interactive `/role` (`/members`) overview card listing admins, members, and recent speakers."""
    open_txt = (
        f"全员开放（默认角色：{format_role_badge(policy.default_member_role)}）"
        if policy.allow_all_members
        else "白名单模式"
    )
    ctx_txt = f"群上下文开 (`{cached_messages_count}`条)" if policy.context_enabled else "群上下文关"
    scope_txt = format_session_scope_badge(effective_session_scope)

    lines: list[str] = []
    if status_note:
        lines.append(f"> {status_note}\n")
    lines.append(f"**当前群策略**：{open_txt} ｜ {scope_txt} ｜ {ctx_txt}")

    if member_rows:
        lines.append("\n**群成员与近期发言人：**")
        for row in member_rows[:14]:
            name = str(row.get("display_name") or "").strip() or mask_open_id(str(row.get("open_id") or ""))
            oid_short = mask_open_id(str(row.get("open_id") or ""))
            if row.get("is_global_admin"):
                badge = "👑 超级管理员"
            elif row.get("is_blocked"):
                badge = "🚫 已封禁"
            else:
                role_key = str(row.get("role") or "none")
                badge = _ROLE_BADGE_LABELS.get(role_key, f"`{role_key}`")
            caps_str = str(row.get("caps_summary") or "").strip()
            caps_part = f" · {caps_str}" if caps_str else ""
            lines.append(f"- **{name}** (`{oid_short}`) — {badge}{caps_part}")
        if len(member_rows) > 14:
            lines.append(f"- _… 其余 {len(member_rows) - 14} 位成员可使用 `/role @成员` 直接配置_")
    else:
        lines.append("\n_暂无已配置成员或近期发言记录；发消息后自动识别发言人，或直接使用 `/role @成员 <角色>` 配置。_")

    elements: list[dict[str, Any]] = [_md("\n".join(lines))]

    configurable = [r for r in member_rows if not r.get("is_global_admin")][:10]
    if configurable:
        elements.append(_hr())
        elements.append(_md("**⚙️ 点击成员配置角色与细粒度权限**"))
        for idx in range(0, len(configurable), 2):
            pair = configurable[idx : idx + 2]
            btn_specs: list[tuple[str, dict[str, Any], str]] = []
            for row in pair:
                oid = str(row.get("open_id") or "")
                raw_name = str(row.get("display_name") or "").strip() or mask_open_id(oid)
                short_name = raw_name if len(raw_name) <= 10 else raw_name[:9] + "…"
                if row.get("is_blocked"):
                    tag = "封禁"
                else:
                    r_val = str(row.get("role") or "")
                    tag = _ROLE_SHORT_LABELS.get(r_val, "默认")
                btn_specs.append(
                    (
                        f"⚙️ {short_name} ({tag})",
                        _rbac_base_payload(
                            "role_open_member",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={"target_open_id": oid, "target_name": raw_name},
                        ),
                        "danger" if row.get("is_blocked") else "default",
                    )
                )
            elements.append(_rbac_button_row(btn_specs))

    from_p2p = bool((menu_ctx or {}).get("from_p2p"))
    elements.extend(
        [
            _hr(),
            _rbac_button_row(
                [
                    (
                        "⚙️ 群配置 (/group)",
                        _rbac_base_payload(
                            "group_open",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                        ),
                        "default",
                    ),
                    *(
                        [
                            (
                                "↩️ 返回群列表",
                                _rbac_base_payload(
                                    "group_list",
                                    chat_id="",
                                    menu_ctx=menu_ctx,
                                ),
                                "default",
                            )
                        ]
                        if from_p2p
                        else []
                    ),
                ]
            ),
            _md(
                "💡 命令行：`/role @成员 <管理员|信任成员|普通成员|只读成员|block|unblock|reset>`（亦支持英文角色名）"
                " 或 `/role @成员 +docs +files -cmd`"
            ),
        ]
    )
    return _card_shell(
        title="🛡️ 群成员与权限管理",
        subtitle="点击成员按钮即时调整角色或单项权限 · 仅管理员可修改",
        template="indigo",
        elements=elements,
        summary="🛡️ 群成员与权限管理",
    )


def build_member_role_card(
    *,
    chat_id: str,
    target_open_id: str,
    display_name: str,
    permissions: EffectivePermissions | None,
    is_global_admin: bool = False,
    is_group_admin: bool = False,
    is_blocked: bool = False,
    status_note: str = "",
    menu_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Interactive per-member role preset & fine-grained capability toggle card."""
    clean_name = (display_name or "").strip() or mask_open_id(target_open_id)
    oid_short = mask_open_id(target_open_id)

    if is_global_admin:
        role_status = "👑 全局超级管理员 (`config.yaml allowed_open_ids`)"
        template = "blue"
    elif is_blocked:
        role_status = "🚫 已在本群封禁（禁止触发机器人）"
        template = "red"
    elif permissions is None:
        role_status = "⚪ 当前未获得本群使用权限"
        template = "grey"
    elif is_group_admin or permissions.is_admin:
        role_status = _ROLE_BADGE_LABELS["admin"]
        template = "blue"
    else:
        role_status = format_role_badge(permissions.role)
        template = "turquoise"

    summary_lines: list[str] = []
    if status_note:
        summary_lines.append(f"> {status_note}\n")
    summary_lines.append(f"- **成员**：**{clean_name}** (`{oid_short}`)")
    summary_lines.append(f"- **当前身份**：{role_status}")

    if permissions is not None and not is_blocked:
        enabled_labels = [
            lbl.split(" ", 1)[0]
            for field_name, lbl in _RBAC_CAP_BUTTONS
            if getattr(permissions, field_name, False)
        ]
        summary_lines.append(
            "- **当前生效能力**："
            + ("、".join(f"`{x}`" for x in enabled_labels) if enabled_labels else "_仅基础群聊对话_")
        )

    elements: list[dict[str, Any]] = [_md("\n".join(summary_lines))]

    if is_global_admin:
        elements.append(_hr())
        elements.append(
            _md("🔒 全局超级管理员由 `config.yaml` 的 `feishu.allowed_open_ids` 保护，拥有全部能力且不可在群内降权或封禁。")
        )
    else:
        active_role = (
            "blocked"
            if is_blocked
            else (permissions.role if permissions is not None else "")
        )
        elements.extend(
            [
                _hr(),
                _md("**🎭 一键切换角色预设**"),
                _rbac_button_row(
                    [
                        (
                            f"{'✅ ' if active_role == 'admin' else ''}{_ROLE_BADGE_LABELS['admin']}",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "admin",
                                },
                            ),
                            "primary" if active_role == "admin" else "default",
                        ),
                        (
                            f"{'✅ ' if active_role == 'trusted_member' else ''}{_ROLE_BADGE_LABELS['trusted_member']}",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "trusted_member",
                                },
                            ),
                            "primary" if active_role == "trusted_member" else "default",
                        ),
                    ]
                ),
                _rbac_button_row(
                    [
                        (
                            f"{'✅ ' if active_role == 'member' else ''}{_ROLE_BADGE_LABELS['member']}",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "member",
                                },
                            ),
                            "primary" if active_role == "member" else "default",
                        ),
                        (
                            f"{'✅ ' if active_role == 'readonly' else ''}{_ROLE_BADGE_LABELS['readonly']}",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "readonly",
                                },
                            ),
                            "primary" if active_role == "readonly" else "default",
                        ),
                    ]
                ),
                _rbac_button_row(
                    [
                        (
                            "✅ 解除封禁" if is_blocked else "🚫 封禁成员",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "unblock" if is_blocked else "block",
                                },
                            ),
                            "default" if is_blocked else "danger",
                        ),
                        (
                            "↩️ 恢复默认",
                            _rbac_base_payload(
                                "role_set_preset",
                                chat_id=chat_id,
                                menu_ctx=menu_ctx,
                                extra={
                                    "target_open_id": target_open_id,
                                    "target_name": clean_name,
                                    "preset": "reset",
                                },
                            ),
                            "default",
                        ),
                    ]
                ),
                _hr(),
                _md("**🔧 单项能力精细开关**"),
            ]
        )
        for idx in range(0, len(_RBAC_CAP_BUTTONS), 2):
            pair = _RBAC_CAP_BUTTONS[idx : idx + 2]
            btn_specs = []
            for field_name, label in pair:
                is_on = bool(permissions is not None and not is_blocked and getattr(permissions, field_name, False))
                btn_specs.append(
                    (
                        f"{'✅' if is_on else '⬜'} {label}",
                        _rbac_base_payload(
                            "role_toggle_cap",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                            extra={
                                "target_open_id": target_open_id,
                                "target_name": clean_name,
                                "capability": field_name,
                            },
                        ),
                        "primary" if is_on else "default",
                    )
                )
            elements.append(_rbac_button_row(btn_specs))

    from_p2p = bool((menu_ctx or {}).get("from_p2p"))
    elements.extend(
        [
            _hr(),
            _rbac_button_row(
                [
                    (
                        "← 返回成员列表",
                        _rbac_base_payload(
                            "role_list",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                        ),
                        "default",
                    ),
                    (
                        "⚙️ 群配置",
                        _rbac_base_payload(
                            "group_open",
                            chat_id=chat_id,
                            menu_ctx=menu_ctx,
                        ),
                        "default",
                    ),
                ]
            ),
            *(
                [
                    _rbac_button_row(
                        [
                            (
                                "↩️ 返回群列表",
                                _rbac_base_payload(
                                    "group_list",
                                    chat_id="",
                                    menu_ctx=menu_ctx,
                                ),
                                "default",
                            )
                        ]
                    )
                ]
                if from_p2p
                else []
            ),
        ]
    )
    return _card_shell(
        title=f"👤 成员权限 · {clean_name}",
        subtitle=f"{oid_short} · 即点即生效",
        template=template,
        elements=elements,
        summary=format_card_summary("👤 成员权限", clean_name),
    )


def build_help_card() -> dict[str, Any]:
    """Help card listing all supported slash commands and usage notes."""
    content = (
        "直接发送消息（可附带图片/文件或粘贴飞书文档/知识库链接）即可驱动本地 Antigravity (`agy`) 协助读写工作区、云盘与飞书云文档。\n\n"
        "**可用斜杠命令：**\n"
        "- `/`（或 `/m`、`/?`、`/menu`）— 弹出**交互式快捷指令面板**（点按钮即可查看状态/配额、热切账号/模型、压缩/中断等）\n"
        "- `/help`（短别名 `/h`）— 显示本帮助卡片\n"
        "- `/status`（短别名 `/s`）— 查看运行状态、当前账号、当前真实模型、工作区、待审批项及完整 Context 信息\n"
        "- `/context [对话ID前缀]`（短别名 `/c`）— 查看当前会话（或指定本机对话）的完整上下文 Token 占用、轮次与压缩统计\n"
        "- `/compact [保留重点]` — 立即压缩当前对话的上下文历史（保留关键摘要，释放窗口空间）\n"
        "- `/swarm <任务>` — 启动原生多 Agent 分布式 Swarm 协作（实时看板刷新，完成后自动发送高清协作关系图）\n"
        "- `/swarm [list|board|graph|posts] [ID前缀]` — 查看当前或本机终端的 Swarm 分布式看板、留言板与协作关系图\n"
        "- `/goal [间隔] <目标>` — 开启持久化后台目标监督（支持跨重启自动定时巡检、动态调间隔、完成后自动汇报）\n"
        "- `/goal [list|now|pause|resume|interval <间隔>|stop]` — 查看、立刻触发、暂停/恢复或停止目标与闹钟\n"
        "- `/remind <时间，如 30m / 08:30> <内容>`（或直接口头让助手定闹钟）— 设定定时提醒或到点自动唤醒助手执行并回复\n"
        "- `/usage [all|账号]`（短别名 `/u`）— 查看当前账号、指定账号或全部账号的配额用量（5 小时 / 周限额剩余百分比与重置时间）\n"
        "- `/account [账号|编号|default <账号>|reset]`（短别名 `/a`、`/user`、`/profile`）— 查看本机 `agy` 账号并免重启热切换当前对话或全局默认账号\n"
        "- `/model [编号|模型ID|default|refresh]`（短别名 `/mod`）— 列出所有可用模型并支持下拉框或编号切换/恢复默认\n"
        "- `/new` — 清空当前对话上下文，开启全新多轮会话\n"
        "- `/topic [--new|--fork] <标题>`（可换行或用 `::` 附带首条任务）— 在「Gemini助手」私聊发建**纯新** `#` 话题，在已有群话题内发**自动 Fork** 当前对话到新 `#` 话题（可用 `--new` 强制纯新）\n"
        "- `/fork [新标题]`（可不带标题自动命名，亦支持换行/`::` 附带任务）— 原生克隆当前对话到全新独立 `#` 话题，与原话题互不干扰\n"
        "- `/rename <新标题>`（短别名 `/rn`）— 原地重命名机器人创建的话题；若为旧话题则自动用新标题建话题并无缝迁移上下文记忆\n"
        "- `/ws [名称]` — 查看工作区白名单或切换当前工作区（切换时自动重置对话）\n"
        "- `/doc [别名]` — 查看已配置飞书文档列表或切换默认文档\n"
        "- `/conv [list 关键词]` — 查看本机 `agy` / Antigravity App 对话列表（按最新时间排序）\n"
        "- `/conv show <ID前缀> [轮数]` — 查看指定本机对话的最近聊天记录\n"
        "- `/conv attach <ID前缀>`（或 `/resume <ID前缀>`）— 接入本机已有对话，后续消息直接续聊\n"
        "- `/conv send <ID前缀> <消息>` — 直接向指定本机对话发送一条消息并流式返回结果\n"
        "- `/conv detach` — 断开当前接入的本机对话，回到新会话\n"
        "- `/approvals` — 列出当前会话中所有待审批的高风险文档/云盘修改\n"
        "- `/confirm <审批编号|all>` — 确认单条或一键批量执行当前会话全部待审批项\n"
        "- `/cancel [审批编号|all]` — 取消单条审批、批量取消全部待审批，或不带参数立即中断运行中的任务\n"
        "- `/now [新指令]`（或 `/steer [新指令]`）— 不等当前回合结束，保留上下文立刻打断并插话执行（不带参数则立刻执行排队消息）\n"
        "- `/queue [clear]`（或 `/q`）— 查看或清空当前会话的待执行队列（运行中发消息默认合并在下一轮一起发送）\n"
        "- `/autoapprove [on|move|off|default]` — 开关免审批模式（`on`=全部直接执行，`move`=仅移动文件免审批，`off`=严格审批）\n"
        "- `/group [群名或ID] [scope hybrid|chat|thread | scope none|workspace_ro|workspace_rw|unrestricted|inherit | ws <工作区|clear> | paths <目录|clear> | default <角色> | admin-scope on|off | member-files on|off | open on|off | context on|off]` — 打开群组策略/跨群管理面板或配置群会话模式、文件访问范围、工作区与成员策略（私聊可管理全部群，仅管理员）\n"
        "- `/role`（或 `/members`）/ `/role <@成员|open_id> [角色|+能力|-能力|block|unblock|reset]` — 打开群成员权限面板或调整单人角色与单项能力（角色支持 `管理员`/`信任成员`/`普通成员`/`只读成员` 或英文名，仅管理员）\n\n"
        "**写操作安全分级：**\n"
        "- 🟢 **低风险（直接执行）**：读取文档、获取大纲、末尾追加内容、上传图片到文档/直接发图到聊天\n"
        "- 🟠 **高风险（按免审批策略执行或弹窗确认）**：替换/删除文档块、移动/删除云盘文件"
    )
    return _card_shell(
        title="🧭 Feishu Agent 使用指南",
        template="blue",
        elements=[_md(content)],
    )
