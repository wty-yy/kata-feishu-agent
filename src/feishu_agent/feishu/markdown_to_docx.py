"""Bidirectional Markdown <-> Feishu Docx block conversion and block outlining."""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any
from urllib.parse import quote, unquote

from feishu_agent.models import DocBlockSummary

# Feishu Docx v1 block_type -> human-readable name / JSON payload key
BLOCK_TYPE_NAMES: dict[int, str] = {
    1: "page",
    2: "text",
    3: "heading1",
    4: "heading2",
    5: "heading3",
    6: "heading4",
    7: "heading5",
    8: "heading6",
    9: "heading7",
    10: "heading8",
    11: "heading9",
    12: "bullet",
    13: "ordered",
    14: "code",
    15: "quote",
    16: "equation",
    17: "todo",
    18: "bitable",
    19: "callout",
    20: "chat_card",
    21: "diagram",
    22: "divider",
    23: "file",
    24: "grid",
    25: "grid_column",
    26: "iframe",
    27: "image",
    28: "isv",
    29: "mindnote",
    30: "sheet",
    31: "table",
    32: "table_cell",
    33: "view",
    34: "quote_container",
    35: "task",
    36: "okr",
    43: "board",
    999: "undefined",
}

# Body blocks whose text elements can be safely updated via `update_text_elements`
EDITABLE_TEXT_BLOCK_FIELDS: dict[int, str] = {
    2: "text",
    3: "heading1",
    4: "heading2",
    5: "heading3",
    6: "heading4",
    7: "heading5",
    8: "heading6",
    9: "heading7",
    10: "heading8",
    11: "heading9",
    12: "bullet",
    13: "ordered",
    14: "code",
    15: "quote",
    17: "todo",
}

ALL_TEXT_BLOCK_FIELDS: dict[int, str] = {
    1: "page",
    **EDITABLE_TEXT_BLOCK_FIELDS,
    16: "equation",
}

# Official Feishu Docx v1 CodeLanguage enum values
CODE_LANGUAGE_MAP: dict[str, int] = {
    "": 1,
    "text": 1,
    "plaintext": 1,
    "plain": 1,
    "txt": 1,
    "abap": 2,
    "ada": 3,
    "apache": 4,
    "apex": 5,
    "assembly": 6,
    "asm": 6,
    "bash": 7,
    "csharp": 8,
    "cs": 8,
    "c#": 8,
    "cpp": 9,
    "c++": 9,
    "cxx": 9,
    "cc": 9,
    "c": 10,
    "cobol": 11,
    "css": 12,
    "coffeescript": 13,
    "d": 14,
    "dart": 15,
    "delphi": 16,
    "django": 17,
    "dockerfile": 18,
    "docker": 18,
    "erlang": 19,
    "fortran": 20,
    "go": 22,
    "golang": 22,
    "groovy": 23,
    "html": 24,
    "htm": 24,
    "http": 26,
    "haskell": 27,
    "hs": 27,
    "json": 28,
    "java": 29,
    "javascript": 30,
    "js": 30,
    "jsx": 30,
    "julia": 31,
    "jl": 31,
    "kotlin": 32,
    "kt": 32,
    "latex": 33,
    "tex": 33,
    "lisp": 34,
    "lua": 36,
    "matlab": 37,
    "makefile": 38,
    "make": 38,
    "markdown": 39,
    "md": 39,
    "nginx": 40,
    "objc": 41,
    "objective-c": 41,
    "objectivec": 41,
    "php": 43,
    "perl": 44,
    "pl": 44,
    "powershell": 46,
    "ps1": 46,
    "prolog": 47,
    "protobuf": 48,
    "proto": 48,
    "python": 49,
    "py": 49,
    "r": 50,
    "ruby": 52,
    "rb": 52,
    "rust": 53,
    "rs": 53,
    "scss": 55,
    "sass": 55,
    "sql": 56,
    "scala": 57,
    "scheme": 58,
    "shell": 60,
    "sh": 60,
    "zsh": 60,
    "swift": 61,
    "thrift": 62,
    "typescript": 63,
    "ts": 63,
    "tsx": 63,
    "vbscript": 64,
    "vb": 65,
    "xml": 66,
    "yaml": 67,
    "yml": 67,
    "cmake": 68,
    "diff": 69,
    "gherkin": 70,
    "graphql": 71,
    "gql": 71,
    "glsl": 72,
    "properties": 73,
    "ini": 73,
    "solidity": 74,
    "sol": 74,
    "toml": 75,
}

CODE_LANGUAGE_NAMES: dict[int, str] = {
    1: "",
    2: "abap",
    3: "ada",
    4: "apache",
    5: "apex",
    6: "asm",
    7: "bash",
    8: "csharp",
    9: "cpp",
    10: "c",
    11: "cobol",
    12: "css",
    13: "coffeescript",
    14: "d",
    15: "dart",
    16: "delphi",
    17: "django",
    18: "dockerfile",
    19: "erlang",
    20: "fortran",
    22: "go",
    23: "groovy",
    24: "html",
    26: "http",
    27: "haskell",
    28: "json",
    29: "java",
    30: "javascript",
    31: "julia",
    32: "kotlin",
    33: "latex",
    34: "lisp",
    36: "lua",
    37: "matlab",
    38: "makefile",
    39: "markdown",
    40: "nginx",
    41: "objc",
    43: "php",
    44: "perl",
    46: "powershell",
    47: "prolog",
    48: "protobuf",
    49: "python",
    50: "r",
    52: "ruby",
    53: "rust",
    55: "scss",
    56: "sql",
    57: "scala",
    58: "scheme",
    60: "shell",
    61: "swift",
    62: "thrift",
    63: "typescript",
    64: "vbscript",
    65: "vb",
    66: "xml",
    67: "yaml",
    68: "cmake",
    69: "diff",
    70: "gherkin",
    71: "graphql",
    72: "glsl",
    73: "ini",
    74: "solidity",
    75: "toml",
}

# Inline Markdown token pattern (priority order matters!)
_INLINE_TOKEN_RE = re.compile(
    r"(?P<escape>\\([\\`*_{}\[\]()#+\-.!~]))"
    r"|(?P<code>(`+)(.+?)\4)"
    r"|(?P<link>\[([^\]]+)\]\((https?://[^\s)]+)\))"
    r"|(?P<bold_italic>\*\*\*(?!\s)(.+?)(?<!\s)\*\*\*)"
    r"|(?P<bold>\*\*(?!\s)(.+?)(?<!\s)\*\*)"
    r"|(?P<bold_under>(?<!\w)__(?!\s)(.+?)(?<!\s)__(?!\w))"
    r"|(?P<strike>~~(?!\s)(.+?)(?<!\s)~~)"
    r"|(?P<italic>(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*))"
    r"|(?P<italic_under>(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w))"
)

# Block-level Markdown line patterns
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*([^\s`~]*).*$")
_HR_RE = re.compile(r"^\s{0,3}(?:-\s*-\s*-[-\s]*|\*\s*\*\s*\*[\*\s]*|_\s*_\s*_[_\s]*)$")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_TODO_RE = re.compile(r"^\s*[-*+]\s+\[([ xX])\]\s*(.*)$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.+)$")
_ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")
_TABLE_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)

# Feishu Docx v1 TextStyle.align enum values
TABLE_ALIGN_LEFT = 1
TABLE_ALIGN_CENTER = 2
TABLE_ALIGN_RIGHT = 3

# Feishu Docx v1 `POST /blocks/:block_id/descendant` limits
MAX_DESCENDANT_BLOCKS = 1000
MAX_TABLE_DESCENDANT_BLOCKS = 900
_MIN_TABLE_COL_WIDTH = 80
_MAX_TABLE_COL_WIDTH = 420
_TARGET_TABLE_WIDTH = 760


def _make_text_run(content: str, style: dict[str, Any] | None = None) -> dict[str, Any]:
    run: dict[str, Any] = {"content": content}
    if style:
        run["text_element_style"] = dict(style)
    return {"text_run": run}


def _merge_runs(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for elem in elements:
        run = elem.get("text_run")
        if not run:
            merged.append(elem)
            continue
        content = run.get("content", "")
        if not content:
            continue
        style = run.get("text_element_style") or {}
        if merged and "text_run" in merged[-1]:
            prev_run = merged[-1]["text_run"]
            prev_style = prev_run.get("text_element_style") or {}
            if prev_style == style:
                prev_run["content"] += content
                continue
        merged.append(_make_text_run(content, style or None))
    return merged


def _parse_inline(text: str, base_style: dict[str, Any]) -> list[dict[str, Any]]:
    if not text:
        return []

    elements: list[dict[str, Any]] = []
    pos = 0

    for match in _INLINE_TOKEN_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            chunk = text[pos:start]
            if chunk:
                elements.append(_make_text_run(chunk, base_style or None))

        kind = match.lastgroup
        if kind == "escape":
            escaped = match.group(2)
            elements.append(_make_text_run(escaped, base_style or None))
        elif kind == "code":
            code_text = match.group(5)
            if code_text:
                code_style = {**base_style, "inline_code": True}
                elements.append(_make_text_run(code_text, code_style))
        elif kind == "link":
            label = match.group(7)
            url = match.group(8)
            link_style = {**base_style, "link": {"url": quote(url, safe="")}}
            elements.extend(_parse_inline(label, link_style))
        elif kind == "bold_italic":
            inner = match.group(10)
            elements.extend(_parse_inline(inner, {**base_style, "bold": True, "italic": True}))
        elif kind == "bold":
            inner = match.group(12)
            elements.extend(_parse_inline(inner, {**base_style, "bold": True}))
        elif kind == "bold_under":
            inner = match.group(14)
            elements.extend(_parse_inline(inner, {**base_style, "bold": True}))
        elif kind == "strike":
            inner = match.group(16)
            elements.extend(_parse_inline(inner, {**base_style, "strikethrough": True}))
        elif kind == "italic":
            inner = match.group(18)
            elements.extend(_parse_inline(inner, {**base_style, "italic": True}))
        elif kind == "italic_under":
            inner = match.group(20)
            elements.extend(_parse_inline(inner, {**base_style, "italic": True}))

        pos = end

    if pos < len(text):
        tail = text[pos:]
        if tail:
            elements.append(_make_text_run(tail, base_style or None))

    return _merge_runs(elements)


def markdown_inline_to_elements(text: str) -> list[dict[str, Any]]:
    """Parse inline Markdown styles into Feishu Docx `text_run` elements.

    Supports bold (`**text**`), italic (`*text*`), inline code (`` `code` ``),
    strikethrough (`~~text~~`), and links (`[label](https://...)`).
    Never emits empty `text_run` elements.
    """
    if not text:
        return []
    return _parse_inline(text, {})


def _is_special_block_start(line: str) -> bool:
    return bool(
        _FENCE_OPEN_RE.match(line)
        or _HR_RE.match(line)
        or _HEADING_RE.match(line)
        or _TODO_RE.match(line)
        or _BULLET_RE.match(line)
        or _ORDERED_RE.match(line)
        or _QUOTE_RE.match(line)
    )


def _find_closing_backticks(text: str, start: int, tick_count: int) -> int:
    """Return index right after the matching closing backtick run, or -1 if unmatched."""
    n = len(text)
    pos = start
    while pos < n:
        if text[pos] == "`":
            end = pos
            while end < n and text[end] == "`":
                end += 1
            if end - pos == tick_count:
                return end
            pos = end
        else:
            pos += 1
    return -1


def _split_table_row(line: str) -> list[str] | None:
    """Split a GFM Markdown pipe table row into trimmed cell strings.

    Returns ``None`` if the line contains no unescaped pipe delimiters outside
    inline code spans. Preserves pipes inside backtick spans and unescapes ``\\|``.
    """
    raw = line.strip()
    if not raw or "|" not in raw:
        return None

    segments: list[str] = []
    buf: list[str] = []
    delim_positions: list[int] = []
    pos = 0
    n = len(raw)

    while pos < n:
        ch = raw[pos]
        if ch == "`":
            tick_end = pos
            while tick_end < n and raw[tick_end] == "`":
                tick_end += 1
            tick_count = tick_end - pos
            closing_end = _find_closing_backticks(raw, tick_end, tick_count)
            if closing_end != -1:
                span = raw[pos:closing_end]
                # GFM 4.10: escaped pipes inside inline code still unescape to `|`
                span = re.sub(r"\\\|", "|", span)
                buf.append(span)
                pos = closing_end
                continue
            buf.append(raw[pos:tick_end])
            pos = tick_end
            continue

        if ch == "|":
            # Count consecutive preceding backslashes currently at the end of buf
            joined = "".join(buf)
            bs_count = 0
            idx_bs = len(joined) - 1
            while idx_bs >= 0 and joined[idx_bs] == "\\":
                bs_count += 1
                idx_bs -= 1
            if bs_count % 2 == 1:
                # Odd backslashes: pipe is escaped; drop the single escaping backslash
                buf = [joined[:-1], "|"]
            else:
                delim_positions.append(pos)
                segments.append(joined)
                buf = []
            pos += 1
            continue

        buf.append(ch)
        pos += 1

    segments.append("".join(buf))

    if not delim_positions:
        return None

    # Strip at most one leading outer pipe and one trailing unescaped outer pipe
    has_leading_pipe = delim_positions[0] == 0
    has_trailing_pipe = delim_positions[-1] == n - 1 and (len(delim_positions) > 1 or not has_leading_pipe)

    if has_leading_pipe:
        segments = segments[1:]
    if has_trailing_pipe and segments:
        segments = segments[:-1]

    if not segments:
        return None
    return [seg.strip() for seg in segments]


def _parse_table_separator(line: str) -> list[int] | None:
    """Parse a GFM table delimiter row into Feishu TextStyle.align values (1=L, 2=C, 3=R)."""
    cells = _split_table_row(line)
    if not cells:
        return None

    alignments: list[int] = []
    for cell in cells:
        if not _TABLE_SEP_CELL_RE.match(cell):
            return None
        left_colon = cell.startswith(":")
        right_colon = cell.endswith(":")
        if left_colon and right_colon:
            alignments.append(TABLE_ALIGN_CENTER)
        elif right_colon:
            alignments.append(TABLE_ALIGN_RIGHT)
        else:
            alignments.append(TABLE_ALIGN_LEFT)
    return alignments


def _is_table_start(lines: list[str], idx: int) -> bool:
    """Return True if lines[idx] and lines[idx + 1] begin a valid GFM pipe table."""
    if idx + 1 >= len(lines):
        return False
    header_line = lines[idx]
    if not header_line.strip():
        return False
    if (
        _FENCE_OPEN_RE.match(header_line)
        or _HEADING_RE.match(header_line)
        or _QUOTE_RE.match(header_line)
        or _HR_RE.match(header_line)
    ):
        return False
    header_cells = _split_table_row(header_line)
    if not header_cells:
        return False
    alignments = _parse_table_separator(lines[idx + 1])
    if not alignments:
        return False
    return len(header_cells) == len(alignments)


def _is_table_body_row(line: str) -> bool:
    """Return True if a non-blank line continues a GFM table body."""
    stripped = line.strip()
    if not stripped:
        return False
    if not stripped.startswith("|") and (
        _FENCE_OPEN_RE.match(line)
        or _HEADING_RE.match(line)
        or _QUOTE_RE.match(line)
        or _HR_RE.match(line)
    ):
        return False
    return _split_table_row(line) is not None


def _split_cell_lines(cell_text: str) -> list[str]:
    """Split a table cell on `<br>` / `<br/>` tags outside inline code spans."""
    if not cell_text:
        return [""]

    parts: list[str] = []
    buf: list[str] = []
    pos = 0
    n = len(cell_text)

    while pos < n:
        ch = cell_text[pos]
        if ch == "`":
            tick_end = pos
            while tick_end < n and cell_text[tick_end] == "`":
                tick_end += 1
            tick_count = tick_end - pos
            closing_end = _find_closing_backticks(cell_text, tick_end, tick_count)
            if closing_end != -1:
                buf.append(cell_text[pos:closing_end])
                pos = closing_end
                continue
            buf.append(cell_text[pos:tick_end])
            pos = tick_end
            continue

        if ch == "<":
            br_match = _TABLE_BR_RE.match(cell_text, pos)
            if br_match:
                parts.append("".join(buf).strip())
                buf = []
                pos = br_match.end()
                continue

        buf.append(ch)
        pos += 1

    parts.append("".join(buf).strip())
    return parts or [""]


def _build_cell_paragraphs(cell_text: str, align: int = TABLE_ALIGN_LEFT) -> list[dict[str, Any]]:
    """Build one or more Feishu text blocks (block_type=2) for a single table cell."""
    paragraphs: list[dict[str, Any]] = []
    for seg in _split_cell_lines(cell_text):
        elements = markdown_inline_to_elements(seg)
        if not elements:
            # Feishu requires every table_cell to contain >=1 child block; blank cells use ""
            elements = [{"text_run": {"content": ""}}]
        text_body: dict[str, Any] = {"elements": elements}
        if align in (TABLE_ALIGN_CENTER, TABLE_ALIGN_RIGHT):
            text_body["style"] = {"align": align}
        paragraphs.append({"block_type": 2, "text": text_body})
    return paragraphs


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _estimate_column_widths(
    table_rows: list[list[list[dict[str, Any]]]],
    col_size: int,
) -> list[int]:
    """Compute proportional pixel widths (>=80px) per column for Feishu TableProperty."""
    if col_size <= 0:
        return []

    weights: list[int] = [4] * col_size
    for row in table_rows:
        for c_idx in range(min(col_size, len(row))):
            for para_blk in row[c_idx]:
                elems = (para_blk.get("text") or {}).get("elements") or []
                plain = "".join(
                    str((e.get("text_run") or {}).get("content") or "")
                    for e in elems
                    if isinstance(e, dict)
                )
                w = max(4, min(48, _display_width(plain)))
                if w > weights[c_idx]:
                    weights[c_idx] = w

    total_weight = sum(weights) or col_size
    target_total = max(_TARGET_TABLE_WIDTH, col_size * 100)
    widths: list[int] = []
    for w in weights:
        px = int(round((w / total_weight) * target_total))
        widths.append(max(_MIN_TABLE_COL_WIDTH, min(_MAX_TABLE_COL_WIDTH, px)))
    return widths


def _collapse_row_paragraphs(
    row: list[list[dict[str, Any]]],
) -> list[list[dict[str, Any]]]:
    """Merge multi-paragraph cells into a single paragraph per cell to save block budget."""
    collapsed: list[list[dict[str, Any]]] = []
    for cell_paras in row:
        if len(cell_paras) <= 1:
            collapsed.append(copy.deepcopy(cell_paras))
            continue
        merged_elements: list[dict[str, Any]] = []
        style: dict[str, Any] | None = None
        for p_idx, para in enumerate(cell_paras):
            text_obj = para.get("text") or {}
            if style is None and isinstance(text_obj.get("style"), dict):
                style = copy.deepcopy(text_obj["style"])
            if p_idx > 0:
                merged_elements.append({"text_run": {"content": "\n"}})
            for elem in text_obj.get("elements") or []:
                merged_elements.append(copy.deepcopy(elem))
        if not merged_elements:
            merged_elements = [{"text_run": {"content": ""}}]
        text_body: dict[str, Any] = {"elements": merged_elements}
        if style:
            text_body["style"] = style
        collapsed.append([{"block_type": 2, "text": text_body}])
    return collapsed


def build_table_descendant_payloads(
    table_block: dict[str, Any],
    *,
    id_prefix: str = "tbl",
    max_blocks: int = MAX_TABLE_DESCENDANT_BLOCKS,
) -> list[tuple[list[str], list[dict[str, Any]]]]:
    """Expand a parsed `block_type=31` table block into Feishu `descendant` payloads.

    Each returned item is ``(children_id, descendants)`` ready for
    ``POST /open-apis/docx/v1/documents/:document_id/blocks/:block_id/descendant``.
    Automatically chunks huge tables by rows (repeating the header row) so each
    request stays strictly within Feishu's 1000-block descendant limit.
    """
    if table_block.get("block_type") != 31:
        raise ValueError(f"Expected block_type=31 table block, got {table_block.get('block_type')!r}")

    raw_rows = table_block.get("table_rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("Table block is missing non-empty 'table_rows' payload.")

    prop_in = (table_block.get("table") or {}).get("property") or {}
    col_size = int(prop_in.get("column_size") or len(raw_rows[0]))
    if col_size <= 0:
        raise ValueError("Table column_size must be >= 1.")

    header_row = bool(prop_in.get("header_row", True))
    raw_widths = prop_in.get("column_width")
    column_width: list[int] | None = None
    if (
        isinstance(raw_widths, list)
        and len(raw_widths) == col_size
        and all(isinstance(w, int) and w >= 50 for w in raw_widths)
    ):
        column_width = list(raw_widths)

    # Normalize every row to exactly `col_size` cells with >=1 paragraph per cell
    normalized_rows: list[list[list[dict[str, Any]]]] = []
    for row in raw_rows:
        norm_row: list[list[dict[str, Any]]] = []
        for c_idx in range(col_size):
            cell_paras = row[c_idx] if c_idx < len(row) else []
            if not cell_paras:
                cell_paras = [{"block_type": 2, "text": {"elements": [{"text_run": {"content": ""}}]}}]
            norm_row.append(cell_paras)
        normalized_rows.append(norm_row)

    effective_max = max(3, min(int(max_blocks), MAX_DESCENDANT_BLOCKS))

    def _row_cost(row: list[list[dict[str, Any]]]) -> int:
        return sum(1 + max(1, len(cell_paras)) for cell_paras in row)

    total_cost = 1 + sum(_row_cost(r) for r in normalized_rows)
    chunks: list[list[list[list[dict[str, Any]]]]] = []

    if total_cost <= effective_max:
        chunks.append(normalized_rows)
    else:
        has_header_to_repeat = header_row and len(normalized_rows) > 1
        header_data = normalized_rows[0] if has_header_to_repeat else None
        body_rows = normalized_rows[1:] if has_header_to_repeat else normalized_rows

        if header_data is not None and 1 + _row_cost(header_data) >= effective_max:
            header_data = _collapse_row_paragraphs(header_data)

        current_chunk: list[list[list[dict[str, Any]]]] = [header_data] if header_data is not None else []
        current_cost = 1 + (_row_cost(header_data) if header_data is not None else 0)

        for row in body_rows:
            candidate = row
            r_cost = _row_cost(candidate)
            base_cost = 1 + (_row_cost(header_data) if header_data is not None else 0)
            if base_cost + r_cost > effective_max:
                candidate = _collapse_row_paragraphs(candidate)
                r_cost = _row_cost(candidate)
            if base_cost + r_cost > effective_max:
                raise ValueError(
                    f"Single table row requires {base_cost + r_cost} descendant blocks, "
                    f"exceeding limit {effective_max}."
                )

            has_body_in_chunk = len(current_chunk) > (1 if header_data is not None else 0)
            if has_body_in_chunk and current_cost + r_cost > effective_max:
                chunks.append(current_chunk)
                current_chunk = [header_data] if header_data is not None else []
                current_cost = base_cost

            current_chunk.append(candidate)
            current_cost += r_cost

        if current_chunk:
            chunks.append(current_chunk)

    payloads: list[tuple[list[str], list[dict[str, Any]]]] = []
    for chunk_idx, chunk_rows in enumerate(chunks):
        tbl_id = f"{id_prefix}_{chunk_idx}"
        cell_ids: list[str] = []
        cell_blocks: list[dict[str, Any]] = []
        leaf_blocks: list[dict[str, Any]] = []

        for r_idx, row in enumerate(chunk_rows):
            for c_idx, cell_paras in enumerate(row):
                cell_id = f"{tbl_id}_r{r_idx}_c{c_idx}"
                cell_ids.append(cell_id)
                para_ids: list[str] = []
                for p_idx, raw_para in enumerate(cell_paras):
                    para_id = f"{cell_id}_p{p_idx}"
                    para_ids.append(para_id)
                    para_copy = copy.deepcopy(raw_para)
                    para_copy["block_id"] = para_id
                    para_copy["block_type"] = int(para_copy.get("block_type") or 2)
                    text_obj = para_copy.setdefault("text", {})
                    if not text_obj.get("elements"):
                        text_obj["elements"] = [{"text_run": {"content": ""}}]
                    para_copy["children"] = []
                    leaf_blocks.append(para_copy)

                cell_blocks.append(
                    {
                        "block_id": cell_id,
                        "block_type": 32,
                        "table_cell": {},
                        "children": para_ids,
                    }
                )

        # Never include read-only `merge_info` or `cells` on table creation!
        table_prop: dict[str, Any] = {
            "row_size": len(chunk_rows),
            "column_size": col_size,
            "header_row": header_row,
        }
        if column_width is not None:
            table_prop["column_width"] = list(column_width)

        table_descendant: dict[str, Any] = {
            "block_id": tbl_id,
            "block_type": 31,
            "table": {"property": table_prop},
            "children": cell_ids,
        }
        descendants = [table_descendant, *cell_blocks, *leaf_blocks]
        payloads.append(([tbl_id], descendants))

    return payloads


def markdown_to_docx_blocks(markdown: str) -> list[dict[str, Any]]:
    """Convert Markdown text into a list of Feishu Docx v1 block payload dicts."""
    if not markdown or not markdown.strip():
        return []

    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    blocks: list[dict[str, Any]] = []
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]

        # Skip blank lines
        if not line.strip():
            idx += 1
            continue

        # 1. Fenced code block
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(1)
            fence_char = fence_marker[0]
            fence_len = len(fence_marker)
            lang_raw = (fence_match.group(2) or "").strip().lower()
            lang_id = CODE_LANGUAGE_MAP.get(lang_raw, 1)
            idx += 1
            code_lines: list[str] = []
            close_re = re.compile(rf"^\s{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$")
            while idx < total:
                if close_re.match(lines[idx]):
                    idx += 1
                    break
                code_lines.append(lines[idx])
                idx += 1
            code_content = "\n".join(code_lines)
            if not code_content:
                code_content = " "
            blocks.append(
                {
                    "block_type": 14,
                    "code": {
                        "elements": [_make_text_run(code_content)],
                        "style": {"language": lang_id, "wrap": True},
                    },
                }
            )
            continue

        # 2. Horizontal rule (must check before bullet list because `* * *` or `---`)
        if _HR_RE.match(line):
            blocks.append({"block_type": 22, "divider": {}})
            idx += 1
            continue

        # 3. Headings (# .. ###### -> block_type 3..8)
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            elements = markdown_inline_to_elements(heading_text)
            if elements:
                field = f"heading{level}"
                blocks.append({"block_type": 2 + level, field: {"elements": elements}})
            idx += 1
            continue

        # 4. Todo checkbox (must check before bullet list!)
        todo_match = _TODO_RE.match(line)
        if todo_match:
            done = todo_match.group(1).lower() == "x"
            todo_text = todo_match.group(2).strip()
            elements = markdown_inline_to_elements(todo_text)
            if elements:
                blocks.append(
                    {
                        "block_type": 17,
                        "todo": {
                            "elements": elements,
                            "style": {"done": done},
                        },
                    }
                )
            idx += 1
            continue

        # 5. Unordered bullet list
        bullet_match = _BULLET_RE.match(line)
        if bullet_match:
            bullet_text = bullet_match.group(1).strip()
            elements = markdown_inline_to_elements(bullet_text)
            if elements:
                blocks.append({"block_type": 12, "bullet": {"elements": elements}})
            idx += 1
            continue

        # 6. Ordered list
        ordered_match = _ORDERED_RE.match(line)
        if ordered_match:
            ordered_text = ordered_match.group(1).strip()
            elements = markdown_inline_to_elements(ordered_text)
            if elements:
                blocks.append({"block_type": 13, "ordered": {"elements": elements}})
            idx += 1
            continue

        # 7. Blockquote (combine contiguous non-blank quote lines into one quote block)
        quote_match = _QUOTE_RE.match(line)
        if quote_match:
            quote_lines: list[str] = []
            while idx < total:
                qm = _QUOTE_RE.match(lines[idx])
                if not qm:
                    break
                content = qm.group(1).strip()
                if not content and quote_lines:
                    idx += 1
                    break
                if content:
                    quote_lines.append(content)
                idx += 1
            quote_text = "\n".join(quote_lines).strip()
            elements = markdown_inline_to_elements(quote_text)
            if elements:
                blocks.append({"block_type": 15, "quote": {"elements": elements}})
            continue

        # 7.5. GFM pipe table (header row + delimiter row + optional body rows)
        if _is_table_start(lines, idx):
            header_cells = _split_table_row(lines[idx]) or []
            alignments = _parse_table_separator(lines[idx + 1]) or []
            col_size = len(header_cells)
            raw_rows: list[list[str]] = [header_cells]
            idx += 2

            while idx < total and _is_table_body_row(lines[idx]):
                parsed_row = _split_table_row(lines[idx])
                if parsed_row is None:
                    break
                if len(parsed_row) < col_size:
                    parsed_row = parsed_row + [""] * (col_size - len(parsed_row))
                elif len(parsed_row) > col_size:
                    parsed_row = parsed_row[:col_size]
                raw_rows.append(parsed_row)
                idx += 1

            table_rows: list[list[list[dict[str, Any]]]] = [
                [
                    _build_cell_paragraphs(cell_text, alignments[c_idx])
                    for c_idx, cell_text in enumerate(row_cells)
                ]
                for row_cells in raw_rows
            ]
            column_widths = _estimate_column_widths(table_rows, col_size)
            blocks.append(
                {
                    "block_type": 31,
                    "table": {
                        "property": {
                            "row_size": len(table_rows),
                            "column_size": col_size,
                            "header_row": True,
                            "column_width": column_widths,
                        }
                    },
                    "table_rows": table_rows,
                    "table_alignments": alignments,
                }
            )
            continue

        # 8. Paragraph: collect contiguous regular text lines
        para_lines: list[str] = [line.strip()]
        idx += 1
        while idx < total:
            nxt = lines[idx]
            if not nxt.strip() or _is_special_block_start(nxt) or _is_table_start(lines, idx):
                break
            para_lines.append(nxt.strip())
            idx += 1
        para_text = "\n".join(para_lines).strip()
        elements = markdown_inline_to_elements(para_text)
        if elements:
            blocks.append({"block_type": 2, "text": {"elements": elements}})

    return blocks


def _get_block_text_container(block: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    block_type = block.get("block_type")
    if isinstance(block_type, int) and block_type in ALL_TEXT_BLOCK_FIELDS:
        field = ALL_TEXT_BLOCK_FIELDS[block_type]
        container = block.get(field)
        if isinstance(container, dict):
            return field, container
    for field in ALL_TEXT_BLOCK_FIELDS.values():
        container = block.get(field)
        if isinstance(container, dict):
            return field, container
    return None, None


def extract_block_plain_text(block: dict[str, Any]) -> str:
    """Extract readable plain text from a Feishu Docx block dict."""
    block_type = block.get("block_type")
    if block_type == 22:
        return "---"
    if block_type == 27:
        token = (block.get("image") or {}).get("token", "")
        return f"[image:{token}]" if token else "[image]"
    if block_type == 23:
        name = (block.get("file") or {}).get("name", "")
        return f"[file:{name}]" if name else "[file]"
    if block_type == 31:
        prop = (block.get("table") or {}).get("property") or {}
        row_size = prop.get("row_size")
        col_size = prop.get("column_size")
        if row_size and col_size:
            return f"[table:{row_size}x{col_size}]"
        return "[table]"

    _, container = _get_block_text_container(block)
    if container is None:
        return ""

    parts: list[str] = []
    for elem in container.get("elements") or []:
        if "text_run" in elem and isinstance(elem["text_run"], dict):
            parts.append(str(elem["text_run"].get("content") or ""))
        elif "mention_user" in elem:
            parts.append("@user")
        elif "mention_doc" in elem and isinstance(elem["mention_doc"], dict):
            md = elem["mention_doc"]
            parts.append(str(md.get("title") or md.get("token") or "doc"))
        elif "equation" in elem and isinstance(elem["equation"], dict):
            parts.append(str(elem["equation"].get("content") or ""))
    return "".join(parts)


def _elements_to_markdown(elements: list[dict[str, Any]], *, raw: bool = False) -> str:
    parts: list[str] = []
    for elem in elements:
        if "text_run" in elem and isinstance(elem["text_run"], dict):
            tr = elem["text_run"]
            content = str(tr.get("content") or "")
            if not content:
                continue
            if raw:
                parts.append(content)
                continue

            style = tr.get("text_element_style") or {}
            if style.get("inline_code"):
                delim = "``" if "`" in content else "`"
                if content.startswith("`") or content.endswith("`"):
                    styled = f"{delim} {content} {delim}"
                else:
                    styled = f"{delim}{content}{delim}"
            else:
                styled = content
                bold = bool(style.get("bold"))
                italic = bool(style.get("italic"))
                strike = bool(style.get("strikethrough"))
                if bold and italic:
                    styled = f"***{styled}***"
                elif bold:
                    styled = f"**{styled}**"
                elif italic:
                    styled = f"*{styled}*"
                if strike:
                    styled = f"~~{styled}~~"

            link = style.get("link")
            if isinstance(link, dict) and link.get("url"):
                url = unquote(str(link["url"]))
                styled = f"[{styled}]({url})"

            parts.append(styled)
        elif "mention_user" in elem:
            parts.append("@user")
        elif "mention_doc" in elem and isinstance(elem["mention_doc"], dict):
            md = elem["mention_doc"]
            title = str(md.get("title") or md.get("token") or "doc")
            url = md.get("url")
            if url and not raw:
                parts.append(f"[{title}]({unquote(str(url))})")
            else:
                parts.append(title)
        elif "equation" in elem and isinstance(elem["equation"], dict):
            eq = str(elem["equation"].get("content") or "").strip()
            parts.append(eq if raw else f"${eq}$")
    return "".join(parts)


def _walk_blocks_in_tree_order(blocks: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int]]:
    """Return `(block, depth)` pairs in document tree order, with safe flat fallback."""
    if not blocks:
        return []

    by_id: dict[str, dict[str, Any]] = {}
    for blk in blocks:
        bid = blk.get("block_id")
        if isinstance(bid, str) and bid:
            by_id[bid] = blk

    if not by_id:
        return [(blk, 0) for blk in blocks]

    # Identify roots: prefer page block(s), else blocks whose parent is missing/empty
    roots: list[dict[str, Any]] = [b for b in blocks if b.get("block_type") == 1]
    if not roots:
        roots = [
            b
            for b in blocks
            if not b.get("parent_id") or b.get("parent_id") not in by_id
        ]

    ordered: list[tuple[dict[str, Any], int]] = []
    visited: set[str] = set()

    def _visit(blk: dict[str, Any], depth: int) -> None:
        bid = blk.get("block_id")
        if isinstance(bid, str) and bid:
            if bid in visited:
                return
            visited.add(bid)
        ordered.append((blk, depth))
        for child_id in blk.get("children") or []:
            child = by_id.get(child_id)
            if child is not None:
                _visit(child, depth + 1)

    for root in roots:
        _visit(root, 0)

    # Gracefully include any orphan blocks not reachable via `children`
    for blk in blocks:
        bid = blk.get("block_id")
        if not isinstance(bid, str) or not bid or bid not in visited:
            _visit(blk, 0)

    return ordered


def _render_table_markdown(
    table_block: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> str:
    table_data = table_block.get("table") or {}
    prop = table_data.get("property") or {}
    row_size = int(prop.get("row_size") or 0)
    col_size = int(prop.get("column_size") or 0)
    cell_ids = list(table_data.get("cells") or table_block.get("children") or [])

    rows: list[list[str]] = []
    if row_size > 0 and col_size > 0 and cell_ids:
        cell_texts: list[str] = []
        for cid in cell_ids:
            cell_blk = by_id.get(cid)
            if cell_blk is None:
                cell_texts.append("")
                continue
            sub_parts: list[str] = []
            for child_id in cell_blk.get("children") or []:
                child_blk = by_id.get(child_id)
                if child_blk is not None:
                    _, container = _get_block_text_container(child_blk)
                    if container is not None:
                        sub_parts.append(
                            _elements_to_markdown(container.get("elements") or []).replace("\n", " ")
                        )
            cell_texts.append("<br>".join(p for p in sub_parts if p).replace("|", "\\|"))

        for r in range(row_size):
            start = r * col_size
            row = cell_texts[start : start + col_size]
            while len(row) < col_size:
                row.append("")
            rows.append(row)
    elif isinstance(table_block.get("table_rows"), list) and table_block["table_rows"]:
        # Pre-upload table block produced directly by `markdown_to_docx_blocks`
        raw_table_rows = table_block["table_rows"]
        col_size = col_size or len(raw_table_rows[0])
        if col_size <= 0:
            return "[table]"
        for row_cells in raw_table_rows:
            rendered_row: list[str] = []
            for c_idx in range(col_size):
                cell_paras = row_cells[c_idx] if c_idx < len(row_cells) else []
                sub_parts = []
                for para_blk in cell_paras:
                    _, container = _get_block_text_container(para_blk)
                    if container is not None:
                        sub_parts.append(
                            _elements_to_markdown(container.get("elements") or []).replace("\n", " ")
                        )
                rendered_row.append("<br>".join(p for p in sub_parts if p).replace("|", "\\|"))
            rows.append(rendered_row)
    else:
        return "[table]"

    if not rows:
        return "[table]"

    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join("---" for _ in range(col_size)) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def docx_blocks_to_markdown(blocks: list[dict[str, Any]]) -> str:
    """Render Feishu Docx block dicts back into readable Markdown."""
    if not blocks:
        return ""

    by_id: dict[str, dict[str, Any]] = {
        b["block_id"]: b for b in blocks if isinstance(b.get("block_id"), str) and b["block_id"]
    }
    has_page = any(b.get("block_type") == 1 for b in blocks)
    walked = _walk_blocks_in_tree_order(blocks)

    # Track blocks rendered internally by container blocks (table, quote_container, callout)
    skip_ids: set[str] = set()

    def _mark_subtree(blk: dict[str, Any]) -> None:
        for cid in blk.get("children") or []:
            if cid not in skip_ids:
                skip_ids.add(cid)
                child = by_id.get(cid)
                if child is not None:
                    _mark_subtree(child)

    rendered_items: list[tuple[str, str]] = []  # (kind, markdown_chunk)
    ordered_counters: dict[tuple[str, int], int] = {}

    for blk, raw_depth in walked:
        bid = blk.get("block_id")
        if isinstance(bid, str) and bid in skip_ids:
            continue

        block_type = blk.get("block_type")
        if block_type == 1:
            # Page root holds document title metadata; body starts at its children
            continue

        body_depth = max(0, raw_depth - 1) if has_page else raw_depth
        indent = "  " * body_depth
        parent_key = (str(blk.get("parent_id") or ""), body_depth)

        if block_type != 13:
            ordered_counters.pop(parent_key, None)

        if isinstance(block_type, int) and 3 <= block_type <= 11:
            level = min(block_type - 2, 6)
            _, container = _get_block_text_container(blk)
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                rendered_items.append(("heading", f"{'#' * level} {text}"))
        elif block_type == 2:
            _, container = _get_block_text_container(blk)
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                rendered_items.append(("text", f"{indent}{text}" if body_depth else text))
        elif block_type == 12:
            _, container = _get_block_text_container(blk)
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                rendered_items.append(("bullet", f"{indent}- {text}"))
        elif block_type == 13:
            _, container = _get_block_text_container(blk)
            style = (container or {}).get("style") or {}
            seq_raw = style.get("sequence")
            if isinstance(seq_raw, str) and seq_raw.isdigit():
                seq_num = int(seq_raw)
                ordered_counters[parent_key] = seq_num
            else:
                seq_num = ordered_counters.get(parent_key, 0) + 1
                ordered_counters[parent_key] = seq_num
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                rendered_items.append(("ordered", f"{indent}{seq_num}. {text}"))
        elif block_type == 17:
            _, container = _get_block_text_container(blk)
            style = (container or {}).get("style") or {}
            checkbox = "x" if style.get("done") else " "
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                rendered_items.append(("todo", f"{indent}- [{checkbox}] {text}"))
        elif block_type == 14:
            _, container = _get_block_text_container(blk)
            style = (container or {}).get("style") or {}
            lang_id = style.get("language", 1)
            lang = CODE_LANGUAGE_NAMES.get(lang_id, "") if isinstance(lang_id, int) else ""
            raw_code = _elements_to_markdown((container or {}).get("elements") or [], raw=True)
            rendered_items.append(("code", f"```{lang}\n{raw_code}\n```"))
        elif block_type == 15:
            _, container = _get_block_text_container(blk)
            text = _elements_to_markdown((container or {}).get("elements") or [])
            if text:
                quoted = "\n".join(f"> {line}" if line else ">" for line in text.split("\n"))
                rendered_items.append(("quote", quoted))
        elif block_type in (19, 34):
            # Callout / quote_container: render child subtree as quoted lines
            child_blocks = [by_id[cid] for cid in (blk.get("children") or []) if cid in by_id]
            _mark_subtree(blk)
            if child_blocks:
                inner_md = docx_blocks_to_markdown(child_blocks)
                if inner_md:
                    quoted = "\n".join(
                        f"> {line}" if line else ">" for line in inner_md.split("\n")
                    )
                    rendered_items.append(("quote", quoted))
        elif block_type == 22:
            rendered_items.append(("divider", "---"))
        elif block_type == 27:
            token = (blk.get("image") or {}).get("token", "")
            rendered_items.append(("image", f"![image](feishu-image://{token})" if token else "![image]()"))
        elif block_type == 23:
            name = (blk.get("file") or {}).get("name", "file")
            rendered_items.append(("file", f"[file: {name}]"))
        elif block_type == 31:
            _mark_subtree(blk)
            rendered_items.append(("table", _render_table_markdown(blk, by_id)))
        else:
            _, container = _get_block_text_container(blk)
            if container is not None:
                text = _elements_to_markdown(container.get("elements") or [])
                if text:
                    rendered_items.append(("other", text))

    if not rendered_items:
        return ""

    list_kinds = {"bullet", "ordered", "todo"}
    out_parts: list[str] = [rendered_items[0][1]]
    prev_kind = rendered_items[0][0]

    for kind, chunk in rendered_items[1:]:
        sep = "\n" if (kind in list_kinds and prev_kind == kind) else "\n\n"
        out_parts.append(sep)
        out_parts.append(chunk)
        prev_kind = kind

    return "".join(out_parts)


def summarize_blocks(blocks: list[dict[str, Any]]) -> list[DocBlockSummary]:
    """Produce structured outline summaries with human-readable type names and nesting levels."""
    walked = _walk_blocks_in_tree_order(blocks)
    summaries: list[DocBlockSummary] = []

    for blk, depth in walked:
        block_id = str(blk.get("block_id") or "")
        parent_raw = blk.get("parent_id")
        parent_id = str(parent_raw) if parent_raw else None
        block_type = int(blk.get("block_type") or 0)
        block_type_name = BLOCK_TYPE_NAMES.get(block_type, f"unknown_{block_type}")
        text = extract_block_plain_text(blk)
        children_ids = [str(cid) for cid in (blk.get("children") or [])]

        summaries.append(
            DocBlockSummary(
                block_id=block_id,
                parent_id=parent_id,
                block_type=block_type,
                block_type_name=block_type_name,
                text=text,
                level=depth,
                children_ids=children_ids,
            )
        )

    return summaries
