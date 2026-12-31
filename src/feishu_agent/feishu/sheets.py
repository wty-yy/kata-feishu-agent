"""High-level Feishu Spreadsheets (电子表格) & Drive-import helpers and mixin."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from feishu_agent.exceptions import DocumentAccessError, FeishuAPIError

MAX_IMPORT_SHEET_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB Feishu Drive import single-file limit
SUPPORTED_SHEET_IMPORT_EXTENSIONS = frozenset({"xlsx", "xls", "csv"})

_SHEET_URL_PATH_RE = re.compile(r"^/(sheets|wiki)/([A-Za-z0-9_-]+)(?:/.*)?$")
_RAW_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{6,128}$")
_SINGLE_CELL_RE = re.compile(r"^([A-Za-z]{1,3})([1-9][0-9]*)$")

_H_ALIGN_MAP: dict[str, int] = {
    "left": 0,
    "center": 1,
    "middle": 1,
    "right": 2,
}
_V_ALIGN_MAP: dict[str, int] = {
    "top": 0,
    "center": 1,
    "middle": 1,
    "bottom": 2,
}
_TEXT_DECORATION_MAP: dict[str, int] = {
    "none": 0,
    "underline": 1,
    "strikethrough": 2,
    "line-through": 2,
    "both": 3,
}
_VALID_BORDER_TYPES = frozenset(
    {
        "FULL_BORDER",
        "OUTER_BORDER",
        "INNER_BORDER",
        "NO_BORDER",
        "LEFT_BORDER",
        "RIGHT_BORDER",
        "TOP_BORDER",
        "BOTTOM_BORDER",
    }
)
_VALID_MERGE_TYPES = frozenset({"MERGE_ALL", "MERGE_ROWS", "MERGE_COLUMNS"})
_VALID_RENDER_OPTIONS = frozenset(
    {"ToString", "FormattedValue", "UnformattedValue", "Formula"}
)


def parse_sheet_target(raw: str) -> tuple[str, str, str | None]:
    """Parse a Feishu Sheet URL, Wiki URL, or raw spreadsheet token -> (kind, token, url)."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise DocumentAccessError("Spreadsheet target cannot be empty.")

    if "://" in cleaned or "/" in cleaned:
        candidate = cleaned if "://" in cleaned else f"https://{cleaned}"
        parsed = urlparse(candidate)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise DocumentAccessError(f"Invalid Feishu spreadsheet URL: {raw!r}")
        match = _SHEET_URL_PATH_RE.match(parsed.path.rstrip("/") or "/")
        if not match:
            raise DocumentAccessError(
                f"Unsupported Feishu spreadsheet URL (expected /sheets/<token> or /wiki/<token>): {raw!r}"
            )
        kind, token = match.group(1), match.group(2)
        return ("wiki" if kind == "wiki" else "sheet"), token, cleaned

    if not _RAW_TOKEN_RE.match(cleaned):
        raise DocumentAccessError(
            f"Invalid spreadsheet target '{raw}': expected a Feishu /sheets/ URL or spreadsheet token."
        )
    return "sheet", cleaned, None


def col_letter_to_index(letters: str) -> int:
    """Convert Excel column letters (e.g. 'A' -> 1, 'Z' -> 26, 'AA' -> 27) to 1-based index."""
    idx = 0
    for ch in letters.strip().upper():
        if not ("A" <= ch <= "Z"):
            raise DocumentAccessError(f"Invalid spreadsheet column label: {letters!r}")
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    if idx < 1:
        raise DocumentAccessError(f"Invalid spreadsheet column label: {letters!r}")
    return idx


def col_index_to_letter(index: int) -> str:
    """Convert a 1-based column index (e.g. 1 -> 'A', 27 -> 'AA') to Excel column letters."""
    if index < 1:
        raise DocumentAccessError(f"Column index must be >= 1, got {index}")
    chars: list[str] = []
    n = index
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def expand_range_for_values(cell_range: str, values: list[list[Any]]) -> str:
    """Expand an empty or top-left anchor cell (e.g. '' or 'B2') to fit a 2D values matrix."""
    clean = (cell_range or "").strip()
    if ":" in clean:
        return clean
    if not values:
        return clean or "A1:A1"
    row_count = len(values)
    col_count = max((len(row) for row in values if isinstance(row, list)), default=1)
    col_count = max(1, col_count)

    anchor = clean or "A1"
    m = _SINGLE_CELL_RE.match(anchor)
    if not m:
        return anchor
    start_col_idx = col_letter_to_index(m.group(1))
    start_row = int(m.group(2))
    end_col = col_index_to_letter(start_col_idx + col_count - 1)
    end_row = start_row + row_count - 1
    return f"{m.group(1).upper()}{start_row}:{end_col}{end_row}"


def normalize_font_size(value: int | float | str) -> str:
    """Format font size for Feishu Sheets v2 style (`<N>pt/1.5`, 9..36)."""
    if isinstance(value, (int, float)):
        size = int(round(value))
        return f"{size}pt/1.5"
    raw = str(value).strip()
    if not raw:
        raise DocumentAccessError("font_size cannot be empty.")
    if "/" in raw:
        return raw
    if raw.lower().endswith("pt"):
        return f"{raw}/1.5"
    if raw.isdigit():
        return f"{raw}pt/1.5"
    return raw


def normalize_style_dict(
    style: dict[str, Any] | None = None,
    *,
    bold: bool | None = None,
    italic: bool | None = None,
    font_size: int | float | str | None = None,
    font_clean: bool | None = None,
    text_decoration: int | str | None = None,
    fore_color: str | None = None,
    back_color: str | None = None,
    h_align: int | str | None = None,
    v_align: int | str | None = None,
    border_type: str | None = None,
    border_color: str | None = None,
    formatter: str | None = None,
    clean: bool | None = None,
) -> dict[str, Any]:
    """Build a valid Feishu Sheets v2 `style` dictionary from flat args and/or raw style dict."""
    out: dict[str, Any] = {}
    font_obj: dict[str, Any] = {}

    if isinstance(style, dict):
        for k, v in style.items():
            if v is None:
                continue
            if k == "font" and isinstance(v, dict):
                font_obj.update({fk: fv for fk, fv in v.items() if fv is not None})
            elif k in ("bold", "italic"):
                font_obj[k] = bool(v)
            elif k in ("fontSize", "font_size"):
                font_obj["fontSize"] = normalize_font_size(v)
            elif k in ("foreColor", "fore_color"):
                out["foreColor"] = str(v).strip()
            elif k in ("backColor", "back_color"):
                out["backColor"] = str(v).strip()
            elif k in ("hAlign", "h_align"):
                out["hAlign"] = _coerce_enum(v, _H_ALIGN_MAP, "h_align", (0, 1, 2))
            elif k in ("vAlign", "v_align"):
                out["vAlign"] = _coerce_enum(v, _V_ALIGN_MAP, "v_align", (0, 1, 2))
            elif k in ("textDecoration", "text_decoration"):
                out["textDecoration"] = _coerce_enum(
                    v, _TEXT_DECORATION_MAP, "text_decoration", (0, 1, 2, 3)
                )
            elif k in ("borderType", "border_type"):
                bt = str(v).strip().upper()
                if bt not in _VALID_BORDER_TYPES:
                    raise DocumentAccessError(
                        f"Unsupported border_type '{v}'. Allowed: {', '.join(sorted(_VALID_BORDER_TYPES))}."
                    )
                out["borderType"] = bt
            elif k in ("borderColor", "border_color"):
                out["borderColor"] = str(v).strip()
            else:
                out[k] = v

    if bold is not None:
        font_obj["bold"] = bool(bold)
    if italic is not None:
        font_obj["italic"] = bool(italic)
    if font_size is not None and str(font_size).strip():
        font_obj["fontSize"] = normalize_font_size(font_size)
    if font_clean is not None:
        font_obj["clean"] = bool(font_clean)
    if font_obj:
        out["font"] = font_obj

    if text_decoration is not None and str(text_decoration).strip() != "":
        out["textDecoration"] = _coerce_enum(
            text_decoration, _TEXT_DECORATION_MAP, "text_decoration", (0, 1, 2, 3)
        )
    if fore_color is not None and fore_color.strip():
        out["foreColor"] = fore_color.strip()
    if back_color is not None and back_color.strip():
        out["backColor"] = back_color.strip()
    if h_align is not None and str(h_align).strip() != "":
        out["hAlign"] = _coerce_enum(h_align, _H_ALIGN_MAP, "h_align", (0, 1, 2))
    if v_align is not None and str(v_align).strip() != "":
        out["vAlign"] = _coerce_enum(v_align, _V_ALIGN_MAP, "v_align", (0, 1, 2))
    if border_type is not None and border_type.strip():
        bt = border_type.strip().upper()
        if bt not in _VALID_BORDER_TYPES:
            raise DocumentAccessError(
                f"Unsupported border_type '{border_type}'. Allowed: {', '.join(sorted(_VALID_BORDER_TYPES))}."
            )
        out["borderType"] = bt
    if border_color is not None and border_color.strip():
        out["borderColor"] = border_color.strip()
    if formatter is not None:
        out["formatter"] = formatter
    if clean is not None:
        out["clean"] = bool(clean)

    return out


def _coerce_enum(
    value: int | str,
    mapping: dict[str, int],
    field_name: str,
    valid_ints: tuple[int, ...],
) -> int:
    if isinstance(value, bool):
        raise DocumentAccessError(f"Invalid {field_name}: {value!r}")
    if isinstance(value, int):
        if value not in valid_ints:
            raise DocumentAccessError(f"Invalid {field_name}: {value}. Allowed: {valid_ints}.")
        return value
    raw = str(value).strip().lower()
    if raw.isdigit():
        num = int(raw)
        if num in valid_ints:
            return num
    if raw in mapping:
        return mapping[raw]
    raise DocumentAccessError(
        f"Invalid {field_name} '{value}'. Allowed: {', '.join(sorted(mapping))} or {valid_ints}."
    )


def _normalize_major_dimension(major_dimension: str) -> str:
    dim = (major_dimension or "").strip().upper()
    if dim in ("ROW", "ROWS"):
        return "ROWS"
    if dim in ("COL", "COLS", "COLUMN", "COLUMNS"):
        return "COLUMNS"
    raise DocumentAccessError(
        f"Unsupported major_dimension '{major_dimension}'. Use 'ROWS' or 'COLUMNS'."
    )


def _sheet_url(domain: str, token: str) -> str:
    host = "my.larksuite.com" if domain == "lark" else "my.feishu.cn"
    return f"https://{host}/sheets/{token}"


def _summarize_sheet_meta(sheet: dict[str, Any]) -> dict[str, Any]:
    grid = sheet.get("grid_properties") if isinstance(sheet.get("grid_properties"), dict) else {}
    return {
        "sheet_id": str(sheet.get("sheet_id") or ""),
        "title": str(sheet.get("title") or ""),
        "index": sheet.get("index"),
        "hidden": bool(sheet.get("hidden", False)),
        "resource_type": str(sheet.get("resource_type") or "sheet"),
        "row_count": grid.get("row_count"),
        "column_count": grid.get("column_count"),
        "frozen_row_count": grid.get("frozen_row_count", 0),
        "frozen_column_count": grid.get("frozen_column_count", 0),
        "merges": sheet.get("merges") or [],
    }


class FeishuSheetsMixin:
    """High-level Feishu Spreadsheets & Excel/CSV Drive-import methods mixed into FeishuDocService."""

    client: Any
    settings: Any

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------
    def resolve_spreadsheet(self, target_or_token: str) -> dict[str, Any]:
        """Resolve a /sheets/ URL, /wiki/ URL (backing a sheet), or raw spreadsheet token."""
        kind, token, raw_url = parse_sheet_target(target_or_token)
        wiki_title = ""
        if kind == "wiki":
            node = self.client.resolve_wiki_node(token)
            obj_type = str(node.get("obj_type") or "").strip().lower()
            obj_token = str(node.get("obj_token") or "").strip()
            if obj_type != "sheet" or not obj_token:
                raise DocumentAccessError(
                    f"Wiki node '{token}' points to obj_type='{obj_type or 'unknown'}', not a Feishu Sheet."
                )
            token = obj_token
            wiki_title = str(node.get("title") or "")
        url = raw_url or _sheet_url(self.settings.feishu.domain, token)
        return {
            "spreadsheet_token": token,
            "title": wiki_title,
            "url": url,
        }

    def _resolve_sheet_tab(
        self,
        spreadsheet_token: str,
        sheet_id_or_name: str = "",
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        sheets = self.client.query_sheets(spreadsheet_token)
        if not sheets:
            raise DocumentAccessError(
                f"Spreadsheet '{spreadsheet_token}' contains no worksheets."
            )
        needle = (sheet_id_or_name or "").strip()
        if not needle:
            chosen = next((s for s in sheets if not s.get("hidden")), sheets[0])
            return str(chosen.get("sheet_id") or ""), chosen, sheets

        for s in sheets:
            if str(s.get("sheet_id") or "") == needle:
                return str(s["sheet_id"]), s, sheets
        for s in sheets:
            if str(s.get("title") or "") == needle:
                return str(s["sheet_id"]), s, sheets
        low = needle.lower()
        for s in sheets:
            if str(s.get("title") or "").lower() == low:
                return str(s["sheet_id"]), s, sheets

        available = ", ".join(
            f"{s.get('title', '')} ({s.get('sheet_id', '')})" for s in sheets
        )
        raise DocumentAccessError(
            f"Worksheet '{needle}' not found in spreadsheet '{spreadsheet_token}'. "
            f"Available tabs: {available}"
        )

    def _qualify_sheet_range(
        self,
        spreadsheet_token: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        values_for_expand: list[list[Any]] | None = None,
    ) -> tuple[str, str, str]:
        raw_range = (cell_range or "").strip()
        tab_hint = (sheet_id_or_name or "").strip()
        sub_range = raw_range

        if "!" in raw_range:
            prefix, rest = raw_range.split("!", 1)
            prefix = prefix.strip().strip("'\"")
            if prefix:
                tab_hint = prefix
            sub_range = rest.strip()

        sheet_id, sheet_meta, _ = self._resolve_sheet_tab(spreadsheet_token, tab_hint)
        sheet_title = str(sheet_meta.get("title") or sheet_id)

        if values_for_expand is not None:
            sub_range = expand_range_for_values(sub_range, values_for_expand)

        full_range = f"{sheet_id}!{sub_range}" if sub_range else sheet_id
        return sheet_id, full_range, sheet_title

    # ------------------------------------------------------------------
    # Drive Import (.xlsx / .xls / .csv -> Native Feishu Sheet)
    # ------------------------------------------------------------------
    def import_file_to_sheet(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        title: str = "",
        poll_timeout_seconds: float = 60.0,
        poll_interval_seconds: float = 1.0,
    ) -> dict[str, Any]:
        """Upload a local .xlsx/.xls/.csv and import it directly into a native Feishu Sheet."""
        path = Path(local_file_path).expanduser().resolve()
        if not path.is_file():
            raise DocumentAccessError(f"Local spreadsheet file not found: {path}")

        ext = path.suffix.lstrip(".").lower()
        if ext not in SUPPORTED_SHEET_IMPORT_EXTENSIONS:
            raise DocumentAccessError(
                f"Unsupported file extension '.{ext or '(none)'}'. "
                f"Supported for Feishu Sheet import: {', '.join(sorted(SUPPORTED_SHEET_IMPORT_EXTENSIONS))}."
            )

        file_bytes = path.read_bytes()
        if not file_bytes:
            raise DocumentAccessError(f"Local spreadsheet file is empty: {path}")
        if len(file_bytes) > MAX_IMPORT_SHEET_SIZE_BYTES:
            raise DocumentAccessError(
                f"Spreadsheet file exceeds 20 MB Feishu Drive import limit "
                f"({len(file_bytes)} bytes): {path.name}"
            )

        target_folder = (folder_token or "").strip()
        if not target_folder:
            root_meta = self.client.get_drive_root_meta()
            target_folder = str(root_meta.get("token") or "").strip()

        clean_title = (title or "").strip() or path.stem
        media_token = self.client.upload_import_media(
            path.name,
            file_bytes,
            obj_type="sheet",
            file_extension=ext,
        )
        task_resp = self.client.create_import_task(
            file_token=media_token,
            file_extension=ext,
            target_type="sheet",
            file_name=clean_title,
            mount_folder_token=target_folder,
        )
        ticket = str(task_resp.get("ticket") or "").strip()
        if not ticket:
            raise FeishuAPIError("create_import_task succeeded without returning ticket")

        deadline = time.monotonic() + max(1.0, float(poll_timeout_seconds))
        sleep_s = max(0.05, float(poll_interval_seconds))
        last_result: dict[str, Any] = {}
        while True:
            last_result = self.client.get_import_task(ticket)
            job_status = last_result.get("job_status")
            if job_status == 0:
                break
            if job_status in (1, 2):
                if time.monotonic() >= deadline:
                    raise FeishuAPIError(
                        f"Timed out waiting for Feishu Sheet import task '{ticket}' "
                        f"(last job_status={job_status})."
                    )
                time.sleep(sleep_s)
                continue
            err_msg = str(last_result.get("job_error_msg") or "unknown import error")
            raise FeishuAPIError(
                f"Feishu Sheet import failed (job_status={job_status}): {err_msg}"
            )

        sheet_token = str(last_result.get("token") or "").strip()
        url = str(last_result.get("url") or "").strip()
        if not url and sheet_token:
            url = _sheet_url(self.settings.feishu.domain, sheet_token)

        return {
            "status": "imported",
            "spreadsheet_token": sheet_token,
            "title": clean_title,
            "folder_token": target_folder,
            "url": url,
            "ticket": ticket,
            "source_file": path.name,
            "size_bytes": len(file_bytes),
        }

    # ------------------------------------------------------------------
    # Spreadsheet Metadata & Creation (Sheets v3)
    # ------------------------------------------------------------------
    def create_spreadsheet(
        self,
        title: str,
        *,
        folder_token: str = "",
        initial_sheet_title: str = "",
        initial_values: list[list[Any]] | None = None,
        header_style: bool = False,
        freeze_header_row: bool = False,
    ) -> dict[str, Any]:
        clean_title = (title or "").strip()
        if not clean_title:
            raise DocumentAccessError("Spreadsheet title cannot be empty.")

        created = self.client.create_spreadsheet(
            clean_title,
            folder_token=(folder_token or "").strip(),
        )
        token = str(created.get("spreadsheet_token") or "").strip()
        if not token:
            raise FeishuAPIError("create_spreadsheet did not return spreadsheet_token")
        url = str(created.get("url") or "").strip() or _sheet_url(
            self.settings.feishu.domain, token
        )

        first_sheet_id = ""
        first_sheet_title = ""
        need_sheet_ops = bool(
            initial_sheet_title.strip()
            or initial_values
            or header_style
            or freeze_header_row
        )
        if need_sheet_ops:
            sheets = self.client.query_sheets(token)
            if sheets:
                first_sheet_id = str(sheets[0].get("sheet_id") or "")
                first_sheet_title = str(sheets[0].get("title") or "")

            props: dict[str, Any] = {}
            if initial_sheet_title.strip():
                props["title"] = initial_sheet_title.strip()
                first_sheet_title = initial_sheet_title.strip()
            if freeze_header_row:
                props["frozenRowCount"] = 1
            if props and first_sheet_id:
                props["sheetId"] = first_sheet_id
                self.client.batch_update_sheets(
                    token, [{"updateSheet": {"properties": props}}]
                )

            if initial_values and first_sheet_id:
                sub = expand_range_for_values("A1", initial_values)
                full_range = f"{first_sheet_id}!{sub}"
                self.client.write_sheet_values(token, full_range, initial_values)

                if header_style and initial_values and isinstance(initial_values[0], list):
                    col_count = max(1, len(initial_values[0]))
                    header_range = f"{first_sheet_id}!A1:{col_index_to_letter(col_count)}1"
                    self.client.style_sheet_cells(
                        token,
                        header_range,
                        normalize_style_dict(
                            bold=True,
                            font_size=11,
                            fore_color="#FFFFFF",
                            back_color="#1F4E78",
                            h_align="center",
                            v_align="middle",
                            border_type="FULL_BORDER",
                            border_color="#D9D9D9",
                        ),
                    )

        return {
            "status": "created",
            "spreadsheet_token": token,
            "title": str(created.get("title") or clean_title),
            "folder_token": str(created.get("folder_token") or folder_token or ""),
            "url": url,
            "initial_sheet_id": first_sheet_id,
            "initial_sheet_title": first_sheet_title,
            "rows_written": len(initial_values) if initial_values else 0,
        }

    def get_spreadsheet_info(self, target_or_token: str) -> dict[str, Any]:
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        meta = self.client.get_spreadsheet(token)
        sheets = self.client.query_sheets(token)
        return {
            "spreadsheet_token": token,
            "title": str(meta.get("title") or resolved.get("title") or ""),
            "owner_id": str(meta.get("owner_id") or ""),
            "url": str(meta.get("url") or resolved["url"]),
            "sheet_count": len(sheets),
            "sheets": [_summarize_sheet_meta(s) for s in sheets],
        }

    def update_spreadsheet_title(self, target_or_token: str, title: str) -> dict[str, Any]:
        clean_title = (title or "").strip()
        if not clean_title:
            raise DocumentAccessError("New spreadsheet title cannot be empty.")
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        self.client.update_spreadsheet_title(token, clean_title)
        return {
            "status": "updated",
            "spreadsheet_token": token,
            "title": clean_title,
            "url": resolved["url"],
        }

    # ------------------------------------------------------------------
    # Reading & Writing Values (Sheets v2)
    # ------------------------------------------------------------------
    def read_sheet(
        self,
        target_or_token: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        ranges: list[str] | None = None,
        value_render_option: str = "ToString",
        date_time_render_option: str = "FormattedString",
        max_rows: int = 500,
    ) -> dict[str, Any]:
        render_opt = (value_render_option or "ToString").strip()
        if render_opt not in _VALID_RENDER_OPTIONS:
            raise DocumentAccessError(
                f"Unsupported value_render_option '{render_opt}'. "
                f"Allowed: {', '.join(sorted(_VALID_RENDER_OPTIONS))}."
            )
        dt_opt = (date_time_render_option or "FormattedString").strip()
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]

        if ranges:
            qualified_ranges: list[str] = []
            for r in ranges:
                _, full_r, _ = self._qualify_sheet_range(
                    token, sheet_id_or_name=sheet_id_or_name, cell_range=r
                )
                qualified_ranges.append(full_r)
            raw = self.client.batch_read_sheet_values(
                token,
                qualified_ranges,
                value_render_option=render_opt,
                date_time_render_option=dt_opt,
            )
            vr_list = raw.get("valueRanges") or []
            out_ranges: list[dict[str, Any]] = []
            for vr in vr_list:
                vals = vr.get("values") or []
                truncated = False
                if max_rows > 0 and len(vals) > max_rows:
                    vals = vals[:max_rows]
                    truncated = True
                out_ranges.append(
                    {
                        "range": vr.get("range", ""),
                        "row_count": len(vals),
                        "truncated": truncated,
                        "values": vals,
                    }
                )
            return {
                "spreadsheet_token": token,
                "url": resolved["url"],
                "revision": raw.get("revision"),
                "value_ranges": out_ranges,
            }

        sheet_id, full_range, sheet_title = self._qualify_sheet_range(
            token, sheet_id_or_name=sheet_id_or_name, cell_range=cell_range
        )
        raw = self.client.read_sheet_values(
            token,
            full_range,
            value_render_option=render_opt,
            date_time_render_option=dt_opt,
        )
        vr = raw.get("valueRange") if isinstance(raw.get("valueRange"), dict) else raw
        vals = vr.get("values") or []
        total_rows = len(vals)
        truncated = False
        if max_rows > 0 and total_rows > max_rows:
            vals = vals[:max_rows]
            truncated = True
        return {
            "spreadsheet_token": token,
            "url": resolved["url"],
            "sheet_id": sheet_id,
            "sheet_title": sheet_title,
            "range": vr.get("range") or full_range,
            "revision": raw.get("revision"),
            "total_rows": total_rows,
            "returned_rows": len(vals),
            "truncated": truncated,
            "values": vals,
        }

    def write_sheet(
        self,
        target_or_token: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        values: list[list[Any]] | None = None,
        value_ranges: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]

        if value_ranges:
            payload_ranges: list[dict[str, Any]] = []
            for item in value_ranges:
                if not isinstance(item, dict):
                    raise DocumentAccessError("Each entry in value_ranges must be a dict.")
                r_values = item.get("values")
                if not isinstance(r_values, list):
                    raise DocumentAccessError("Each value_ranges entry requires a 2D 'values' list.")
                _, full_r, _ = self._qualify_sheet_range(
                    token,
                    sheet_id_or_name=str(item.get("sheet_id_or_name") or sheet_id_or_name),
                    cell_range=str(item.get("range") or item.get("cell_range") or ""),
                    values_for_expand=r_values,
                )
                payload_ranges.append({"range": full_r, "values": r_values})
            resp = self.client.batch_write_sheet_values(token, payload_ranges)
            return {
                "status": "written",
                "spreadsheet_token": token,
                "url": resolved["url"],
                "ranges_count": len(payload_ranges),
                "response": resp,
            }

        if values is None or not isinstance(values, list):
            raise DocumentAccessError("Must provide either `values` (2D list) or `value_ranges`.")
        sheet_id, full_range, sheet_title = self._qualify_sheet_range(
            token,
            sheet_id_or_name=sheet_id_or_name,
            cell_range=cell_range,
            values_for_expand=values,
        )
        resp = self.client.write_sheet_values(token, full_range, values)
        return {
            "status": "written",
            "spreadsheet_token": token,
            "url": resolved["url"],
            "sheet_id": sheet_id,
            "sheet_title": sheet_title,
            "updated_range": resp.get("updatedRange") or full_range,
            "updated_rows": resp.get("updatedRows", len(values)),
            "updated_columns": resp.get("updatedColumns"),
            "updated_cells": resp.get("updatedCells"),
            "revision": resp.get("revision"),
        }

    def append_sheet_rows(
        self,
        target_or_token: str,
        values: list[list[Any]],
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        prepend: bool = False,
        insert_data_option: str = "INSERT_ROWS",
    ) -> dict[str, Any]:
        if not isinstance(values, list) or not values:
            raise DocumentAccessError("values must be a non-empty 2D list of rows.")
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]

        sheet_id, full_range, sheet_title = self._qualify_sheet_range(
            token,
            sheet_id_or_name=sheet_id_or_name,
            cell_range=cell_range,
            values_for_expand=values if prepend and not cell_range else None,
        )
        if prepend:
            resp = self.client.prepend_sheet_values(token, full_range, values)
            return {
                "status": "prepended",
                "spreadsheet_token": token,
                "url": resolved["url"],
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "range": full_range,
                "rows_added": len(values),
                "response": resp,
            }

        opt = (insert_data_option or "INSERT_ROWS").strip().upper()
        if opt not in ("INSERT_ROWS", "OVERWRITE"):
            raise DocumentAccessError(
                f"Unsupported insert_data_option '{insert_data_option}'. Use 'INSERT_ROWS' or 'OVERWRITE'."
            )
        resp = self.client.append_sheet_values(
            token, full_range, values, insert_data_option=opt
        )
        return {
            "status": "appended",
            "spreadsheet_token": token,
            "url": resolved["url"],
            "sheet_id": sheet_id,
            "sheet_title": sheet_title,
            "table_range": resp.get("tableRange") or full_range,
            "updates": resp.get("updates") or resp,
            "rows_added": len(values),
        }

    # ------------------------------------------------------------------
    # Styling & Merging (Sheets v2)
    # ------------------------------------------------------------------
    def style_sheet(
        self,
        target_or_token: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        style: dict[str, Any] | None = None,
        batch_styles: list[dict[str, Any]] | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        font_size: int | float | str | None = None,
        text_decoration: int | str | None = None,
        fore_color: str | None = None,
        back_color: str | None = None,
        h_align: int | str | None = None,
        v_align: int | str | None = None,
        border_type: str | None = None,
        border_color: str | None = None,
        formatter: str | None = None,
        clean: bool | None = None,
        merge_type: str = "",
        unmerge: bool = False,
    ) -> dict[str, Any]:
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        actions_done: list[str] = []
        details: dict[str, Any] = {}

        if batch_styles:
            items: list[dict[str, Any]] = []
            for entry in batch_styles:
                if not isinstance(entry, dict):
                    raise DocumentAccessError("Each batch_styles entry must be a dict.")
                raw_ranges = entry.get("ranges")
                if isinstance(raw_ranges, str):
                    raw_ranges = [raw_ranges]
                elif not raw_ranges and entry.get("range"):
                    raw_ranges = [str(entry["range"])]
                if not isinstance(raw_ranges, list) or not raw_ranges:
                    raise DocumentAccessError("Each batch_styles entry requires 'ranges' or 'range'.")
                qualified = []
                for r in raw_ranges:
                    _, full_r, _ = self._qualify_sheet_range(
                        token,
                        sheet_id_or_name=str(entry.get("sheet_id_or_name") or sheet_id_or_name),
                        cell_range=str(r),
                    )
                    qualified.append(full_r)
                norm_style = normalize_style_dict(
                    entry.get("style") if isinstance(entry.get("style"), dict) else None,
                    bold=entry.get("bold"),
                    italic=entry.get("italic"),
                    font_size=entry.get("font_size"),
                    text_decoration=entry.get("text_decoration"),
                    fore_color=entry.get("fore_color"),
                    back_color=entry.get("back_color"),
                    h_align=entry.get("h_align"),
                    v_align=entry.get("v_align"),
                    border_type=entry.get("border_type"),
                    border_color=entry.get("border_color"),
                    formatter=entry.get("formatter"),
                    clean=entry.get("clean"),
                )
                if not norm_style:
                    raise DocumentAccessError("A batch_styles entry resolved to an empty style.")
                items.append({"ranges": qualified, "style": norm_style})
            details["batch_style"] = self.client.batch_style_sheet_cells(token, items)
            actions_done.append("batch_style")

        norm_single = normalize_style_dict(
            style,
            bold=bold,
            italic=italic,
            font_size=font_size,
            text_decoration=text_decoration,
            fore_color=fore_color,
            back_color=back_color,
            h_align=h_align,
            v_align=v_align,
            border_type=border_type,
            border_color=border_color,
            formatter=formatter,
            clean=clean,
        )

        clean_merge = (merge_type or "").strip().upper()
        if clean_merge and unmerge:
            raise DocumentAccessError("Cannot set both `merge_type` and `unmerge=True` simultaneously.")
        if clean_merge and clean_merge not in _VALID_MERGE_TYPES:
            raise DocumentAccessError(
                f"Unsupported merge_type '{merge_type}'. Allowed: {', '.join(sorted(_VALID_MERGE_TYPES))}."
            )

        if norm_single or clean_merge or unmerge:
            if not cell_range.strip():
                raise DocumentAccessError(
                    "cell_range is required when applying a single style, merge_type, or unmerge."
                )
            sheet_id, full_range, sheet_title = self._qualify_sheet_range(
                token, sheet_id_or_name=sheet_id_or_name, cell_range=cell_range
            )
            details["sheet_id"] = sheet_id
            details["sheet_title"] = sheet_title
            details["range"] = full_range
            if norm_single:
                details["style"] = self.client.style_sheet_cells(token, full_range, norm_single)
                actions_done.append("style")
            if clean_merge:
                details["merge"] = self.client.merge_sheet_cells(
                    token, full_range, merge_type=clean_merge
                )
                actions_done.append(f"merge:{clean_merge}")
            if unmerge:
                details["unmerge"] = self.client.unmerge_sheet_cells(token, full_range)
                actions_done.append("unmerge")

        if not actions_done:
            raise DocumentAccessError(
                "No style, batch_styles, merge_type, or unmerge operation specified."
            )

        return {
            "status": "styled",
            "spreadsheet_token": token,
            "url": resolved["url"],
            "actions": actions_done,
            **details,
        }

    # ------------------------------------------------------------------
    # Worksheet Tabs Management (Sheets v2 sheets_batch_update)
    # ------------------------------------------------------------------
    def manage_sheet_tabs(
        self,
        target_or_token: str,
        action: str,
        *,
        sheet_id_or_name: str = "",
        title: str = "",
        index: int | None = None,
        hidden: bool | None = None,
        frozen_row_count: int | None = None,
        frozen_col_count: int | None = None,
        protect_lock: str = "",
        protect_info: str = "",
    ) -> dict[str, Any]:
        act = (action or "").strip().lower()
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]

        if act == "add":
            clean_title = (title or "").strip()
            if not clean_title:
                raise DocumentAccessError("title is required for manage_sheet_tabs(action='add').")
            props: dict[str, Any] = {"title": clean_title}
            if index is not None:
                props["index"] = int(index)
            resp = self.client.batch_update_sheets(token, [{"addSheet": {"properties": props}}])
            return {
                "status": "ok",
                "action": "add",
                "spreadsheet_token": token,
                "url": resolved["url"],
                "replies": resp.get("replies") or [],
            }

        if act == "copy":
            sheet_id, _, _ = self._resolve_sheet_tab(token, sheet_id_or_name)
            dest: dict[str, Any] = {}
            if title.strip():
                dest["title"] = title.strip()
            req_obj: dict[str, Any] = {"source": {"sheetId": sheet_id}}
            if dest:
                req_obj["destination"] = dest
            resp = self.client.batch_update_sheets(token, [{"copySheet": req_obj}])
            return {
                "status": "ok",
                "action": "copy",
                "spreadsheet_token": token,
                "source_sheet_id": sheet_id,
                "url": resolved["url"],
                "replies": resp.get("replies") or [],
            }

        if act in ("rename", "update", "update_properties"):
            sheet_id, _, _ = self._resolve_sheet_tab(token, sheet_id_or_name)
            props = {"sheetId": sheet_id}
            if title.strip():
                props["title"] = title.strip()
            if index is not None:
                props["index"] = int(index)
            if hidden is not None:
                props["hidden"] = bool(hidden)
            if frozen_row_count is not None:
                props["frozenRowCount"] = max(0, int(frozen_row_count))
            if frozen_col_count is not None:
                props["frozenColCount"] = max(0, int(frozen_col_count))
            if protect_lock.strip():
                lock_val = protect_lock.strip().upper()
                if lock_val not in ("LOCK", "UNLOCK"):
                    raise DocumentAccessError("protect_lock must be 'LOCK' or 'UNLOCK'.")
                protect_obj: dict[str, Any] = {"lock": lock_val}
                if protect_info.strip():
                    protect_obj["lockInfo"] = protect_info.strip()
                props["protect"] = protect_obj
            if len(props) <= 1:
                raise DocumentAccessError(
                    "Provide at least one property to update (title, index, hidden, "
                    "frozen_row_count, frozen_col_count, or protect_lock)."
                )
            resp = self.client.batch_update_sheets(token, [{"updateSheet": {"properties": props}}])
            return {
                "status": "ok",
                "action": act,
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "url": resolved["url"],
                "replies": resp.get("replies") or [],
            }

        if act == "delete":
            raise DocumentAccessError(
                "Deleting a worksheet tab is destructive; use `propose_delete_sheet_tab` instead."
            )

        raise DocumentAccessError(
            f"Unsupported manage_sheet_tabs action '{action}'. "
            "Use 'add', 'copy', 'rename', or 'update_properties'."
        )

    # ------------------------------------------------------------------
    # Rows & Columns Dimension Operations (1-based inclusive user API!)
    # ------------------------------------------------------------------
    def manage_sheet_dimensions(
        self,
        target_or_token: str,
        action: str,
        major_dimension: str,
        *,
        sheet_id_or_name: str = "",
        start_index: int | None = None,
        end_index: int | None = None,
        length: int | None = None,
        fixed_size: int | None = None,
        visible: bool | None = None,
        destination_index: int | None = None,
        inherit_style: str = "",
    ) -> dict[str, Any]:
        """Manage rows/columns with consistent 1-based inclusive indices (`start_index >= 1`).

        Internally translates to Feishu's exact API conventions:
        - `insert` (`POST /insert_dimension_range`): 0-based `[start-1, end)`
        - `move` (`POST /sheets/v3/.../move_dimension`): 0-based `[start-1, end)` & `dest-1`
        - `update` (`PUT /dimension_range`): 1-based inclusive `[start, end]`
        - `add` (`POST /dimension_range`): appends `length` rows/columns at the end
        """
        act = (action or "").strip().lower()
        dim = _normalize_major_dimension(major_dimension)
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        sheet_id, sheet_meta, _ = self._resolve_sheet_tab(token, sheet_id_or_name)
        sheet_title = str(sheet_meta.get("title") or sheet_id)

        if act == "add":
            if length is None or int(length) <= 0 or int(length) > 5000:
                raise DocumentAccessError("length must be between 1 and 5000 for action='add'.")
            resp = self.client.add_sheet_dimension(
                token, sheet_id, major_dimension=dim, length=int(length)
            )
            return {
                "status": "ok",
                "action": "add",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "major_dimension": dim,
                "length": int(length),
                "response": resp,
            }

        if act == "delete":
            raise DocumentAccessError(
                "Deleting rows/columns is destructive; use `propose_delete_sheet_dimension` instead."
            )

        if start_index is None or int(start_index) < 1:
            raise DocumentAccessError("start_index must be a 1-based integer >= 1.")
        s_idx = int(start_index)
        e_idx = int(end_index) if end_index is not None else s_idx
        if e_idx < s_idx:
            raise DocumentAccessError(
                f"end_index ({e_idx}) must be >= start_index ({s_idx})."
            )
        if (e_idx - s_idx + 1) > 5000:
            raise DocumentAccessError("Feishu Sheets dimension operations support at most 5000 rows/columns per call.")

        if act == "insert":
            inh = (inherit_style or "").strip().upper()
            if inh and inh not in ("BEFORE", "AFTER"):
                raise DocumentAccessError("inherit_style must be 'BEFORE', 'AFTER', or empty.")
            # Translate 1-based inclusive [s_idx, e_idx] -> 0-based half-open [s_idx-1, e_idx)
            resp = self.client.insert_sheet_dimension(
                token,
                sheet_id,
                major_dimension=dim,
                start_index=s_idx - 1,
                end_index=e_idx,
                inherit_style=inh,
            )
            return {
                "status": "ok",
                "action": "insert",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "major_dimension": dim,
                "start_index": s_idx,
                "end_index": e_idx,
                "count": e_idx - s_idx + 1,
                "response": resp,
            }

        if act == "update":
            if fixed_size is None and visible is None:
                raise DocumentAccessError(
                    "Provide `fixed_size` (pixels) and/or `visible` (bool) for action='update'."
                )
            resp = self.client.update_sheet_dimension(
                token,
                sheet_id,
                major_dimension=dim,
                start_index=s_idx,
                end_index=e_idx,
                fixed_size=int(fixed_size) if fixed_size is not None else None,
                visible=bool(visible) if visible is not None else None,
            )
            return {
                "status": "ok",
                "action": "update",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "major_dimension": dim,
                "start_index": s_idx,
                "end_index": e_idx,
                "fixed_size": fixed_size,
                "visible": visible,
                "response": resp,
            }

        if act == "move":
            if destination_index is None or int(destination_index) < 1:
                raise DocumentAccessError(
                    "destination_index must be a 1-based integer >= 1 for action='move'."
                )
            dest = int(destination_index)
            resp = self.client.move_sheet_dimension(
                token,
                sheet_id,
                major_dimension=dim,
                start_index=s_idx - 1,
                end_index=e_idx,
                destination_index=dest - 1,
            )
            return {
                "status": "ok",
                "action": "move",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "major_dimension": dim,
                "start_index": s_idx,
                "end_index": e_idx,
                "destination_index": dest,
                "response": resp,
            }

        raise DocumentAccessError(
            f"Unsupported manage_sheet_dimensions action '{action}'. "
            "Use 'add', 'insert', 'update', or 'move'."
        )

    # ------------------------------------------------------------------
    # Auto-Filter Management (Sheets v3)
    # ------------------------------------------------------------------
    def manage_sheet_filter(
        self,
        target_or_token: str,
        action: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        col: str = "",
        condition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        act = (action or "").strip().lower()
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        sheet_id, sheet_meta, _ = self._resolve_sheet_tab(token, sheet_id_or_name)
        sheet_title = str(sheet_meta.get("title") or sheet_id)

        if act == "get":
            resp = self.client.get_sheet_filter(token, sheet_id)
            flt_info = resp.get("sheet_filter_info", resp)
            return {
                "status": "ok",
                "action": "get",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "filter": flt_info,
            }
        if act == "create":
            if not cell_range.strip():
                raise DocumentAccessError("cell_range is required for manage_sheet_filter(action='create').")
            _, full_range, _ = self._qualify_sheet_range(
                token, sheet_id_or_name=sheet_id, cell_range=cell_range
            )
            resp = self.client.create_sheet_filter(
                token,
                sheet_id,
                range_str=full_range,
                col=(col or "").strip().upper(),
                condition=condition,
            )
            return {
                "status": "ok",
                "action": "create",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "range": full_range,
                "response": resp,
            }
        if act == "update":
            if not col.strip() or not isinstance(condition, dict):
                raise DocumentAccessError(
                    "col (e.g. 'A') and condition dict are required for manage_sheet_filter(action='update')."
                )
            resp = self.client.update_sheet_filter(
                token,
                sheet_id,
                col=col.strip().upper(),
                condition=condition,
            )
            return {
                "status": "ok",
                "action": "update",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "col": col.strip().upper(),
                "response": resp,
            }
        if act == "delete":
            resp = self.client.delete_sheet_filter(token, sheet_id)
            return {
                "status": "ok",
                "action": "delete",
                "spreadsheet_token": token,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "response": resp,
            }
        raise DocumentAccessError(
            f"Unsupported manage_sheet_filter action '{action}'. Use 'get', 'create', 'update', or 'delete'."
        )

    # ------------------------------------------------------------------
    # Find & Replace (Sheets v3)
    # ------------------------------------------------------------------
    def find_in_sheet(
        self,
        target_or_token: str,
        find_text: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        if find_text == "":
            raise DocumentAccessError("find_text cannot be empty.")
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        sheet_id, full_range, sheet_title = self._qualify_sheet_range(
            token, sheet_id_or_name=sheet_id_or_name, cell_range=cell_range
        )
        resp = self.client.find_in_sheet(
            token,
            sheet_id,
            find_text=find_text,
            range_str=full_range,
            match_case=match_case,
            match_entire_cell=match_entire_cell,
            search_by_regex=search_by_regex,
            include_formulas=include_formulas,
        )
        find_res = resp.get("find_result") if isinstance(resp.get("find_result"), dict) else resp
        return {
            "spreadsheet_token": token,
            "sheet_id": sheet_id,
            "sheet_title": sheet_title,
            "range": full_range,
            "matched_cells": find_res.get("matched_cells") or [],
            "matched_formula_cells": find_res.get("matched_formula_cells") or [],
            "rows_count": find_res.get("rows_count", 0),
        }

    def replace_in_sheet(
        self,
        target_or_token: str,
        find_text: str,
        replacement: str,
        *,
        sheet_id_or_name: str = "",
        cell_range: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        if find_text == "":
            raise DocumentAccessError("find_text cannot be empty.")
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        sheet_id, full_range, sheet_title = self._qualify_sheet_range(
            token, sheet_id_or_name=sheet_id_or_name, cell_range=cell_range
        )
        resp = self.client.replace_in_sheet(
            token,
            sheet_id,
            find_text=find_text,
            replacement=replacement,
            range_str=full_range,
            match_case=match_case,
            match_entire_cell=match_entire_cell,
            search_by_regex=search_by_regex,
            include_formulas=include_formulas,
        )
        rep_res = resp.get("replace_result") if isinstance(resp.get("replace_result"), dict) else resp
        return {
            "status": "replaced",
            "spreadsheet_token": token,
            "sheet_id": sheet_id,
            "sheet_title": sheet_title,
            "range": full_range,
            "matched_cells": rep_res.get("matched_cells") or [],
            "matched_formula_cells": rep_res.get("matched_formula_cells") or [],
            "rows_count": rep_res.get("rows_count", 0),
        }

    # ------------------------------------------------------------------
    # High-risk Destructive Operations (Two-phase Approval)
    # ------------------------------------------------------------------
    def prepare_delete_sheet_tab(
        self,
        target_or_token: str,
        sheet_id_or_name: str,
    ) -> dict[str, Any]:
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        meta = self.client.get_spreadsheet(token)
        sheet_id, sheet_meta, all_sheets = self._resolve_sheet_tab(token, sheet_id_or_name)
        if len(all_sheets) <= 1:
            raise DocumentAccessError(
                f"Cannot delete the only remaining worksheet '{sheet_meta.get('title') or sheet_id}' "
                f"in spreadsheet '{token}'."
            )
        spreadsheet_title = str(meta.get("title") or resolved.get("title") or token)
        sheet_title = str(sheet_meta.get("title") or sheet_id)
        grid = sheet_meta.get("grid_properties") if isinstance(sheet_meta.get("grid_properties"), dict) else {}
        size_hint = f"{grid.get('row_count', '?')} 行 × {grid.get('column_count', '?')} 列"
        return {
            "action_type": "delete_sheet_tab",
            "document_id": token,
            "doc_label": f"{spreadsheet_title} ({token})",
            "summary": f"删除电子表格 `{spreadsheet_title}` 中的工作表 `{sheet_title}` (`{sheet_id}`)",
            "preview_before": f"工作表: {sheet_title} (sheet_id={sheet_id}, 规模={size_hint})",
            "preview_after": "(永久删除该工作表标签页及其全部数据)",
            "payload": {
                "spreadsheet_token": token,
                "spreadsheet_title": spreadsheet_title,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
            },
        }

    def prepare_delete_sheet_dimension(
        self,
        target_or_token: str,
        major_dimension: str,
        start_index: int,
        end_index: int,
        *,
        sheet_id_or_name: str = "",
    ) -> dict[str, Any]:
        dim = _normalize_major_dimension(major_dimension)
        s_idx = int(start_index)
        e_idx = int(end_index)
        if s_idx < 1 or e_idx < s_idx:
            raise DocumentAccessError(
                f"Invalid 1-based inclusive range: start_index={s_idx}, end_index={e_idx}."
            )
        if (e_idx - s_idx + 1) > 5000:
            raise DocumentAccessError("Cannot delete more than 5000 rows/columns in one request.")
        resolved = self.resolve_spreadsheet(target_or_token)
        token = resolved["spreadsheet_token"]
        meta = self.client.get_spreadsheet(token)
        sheet_id, sheet_meta, _ = self._resolve_sheet_tab(token, sheet_id_or_name)
        spreadsheet_title = str(meta.get("title") or resolved.get("title") or token)
        sheet_title = str(sheet_meta.get("title") or sheet_id)
        dim_zh = "行" if dim == "ROWS" else "列"
        count = e_idx - s_idx + 1
        return {
            "action_type": "delete_sheet_dimension",
            "document_id": token,
            "doc_label": f"{spreadsheet_title} ({token})",
            "summary": f"删除工作表 `{sheet_title}` 的第 {s_idx}–{e_idx} {dim_zh}（共 {count} {dim_zh}）",
            "preview_before": f"工作表: {sheet_title} (`{sheet_id}`), 维度: {dim}, 范围: 第 {s_idx} 至第 {e_idx} {dim_zh}",
            "preview_after": f"(删除这 {count} {dim_zh}及其单元格数据)",
            "payload": {
                "spreadsheet_token": token,
                "spreadsheet_title": spreadsheet_title,
                "sheet_id": sheet_id,
                "sheet_title": sheet_title,
                "major_dimension": dim,
                "start_index": s_idx,
                "end_index": e_idx,
            },
        }

    def _execute_delete_sheet_tab(self, payload: dict[str, Any]) -> dict[str, Any]:
        token = str(payload.get("spreadsheet_token") or "").strip()
        sheet_id = str(payload.get("sheet_id") or "").strip()
        if not token or not sheet_id:
            raise DocumentAccessError("Invalid delete_sheet_tab approval payload.")
        resp = self.client.batch_update_sheets(
            token, [{"deleteSheet": {"sheetId": sheet_id}}]
        )
        return {
            "status": "executed",
            "action_type": "delete_sheet_tab",
            "spreadsheet_token": token,
            "sheet_id": sheet_id,
            "sheet_title": str(payload.get("sheet_title") or ""),
            "replies": resp.get("replies") or [],
        }

    def _execute_delete_sheet_dimension(self, payload: dict[str, Any]) -> dict[str, Any]:
        token = str(payload.get("spreadsheet_token") or "").strip()
        sheet_id = str(payload.get("sheet_id") or "").strip()
        dim = str(payload.get("major_dimension") or "").strip().upper()
        start_index = payload.get("start_index")
        end_index = payload.get("end_index")
        if not token or not sheet_id or dim not in ("ROWS", "COLUMNS") or not start_index or not end_index:
            raise DocumentAccessError("Invalid delete_sheet_dimension approval payload.")
        resp = self.client.delete_sheet_dimension(
            token,
            sheet_id,
            major_dimension=dim,
            start_index=int(start_index),
            end_index=int(end_index),
        )
        return {
            "status": "executed",
            "action_type": "delete_sheet_dimension",
            "spreadsheet_token": token,
            "sheet_id": sheet_id,
            "sheet_title": str(payload.get("sheet_title") or ""),
            "major_dimension": dim,
            "start_index": int(start_index),
            "end_index": int(end_index),
            "response": resp,
        }
