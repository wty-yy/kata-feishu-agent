"""High-level Feishu Docx and Wiki service implementing DocsServiceProtocol."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from feishu_agent.config import Settings
from feishu_agent.exceptions import AuthorizationError, DocumentAccessError
from feishu_agent.feishu.markdown_to_docx import (
    BLOCK_TYPE_NAMES,
    EDITABLE_TEXT_BLOCK_FIELDS,
    build_table_descendant_payloads,
    docx_blocks_to_markdown,
    extract_block_plain_text,
    markdown_inline_to_elements,
    markdown_to_docx_blocks,
    summarize_blocks,
)
from feishu_agent.feishu.sheets import FeishuSheetsMixin
from feishu_agent.models import DocContent, DocRef, PendingApproval
from feishu_agent.protocols import FeishuClientProtocol

MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB Feishu Docx image limit
MAX_IM_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB Feishu IM image limit (`im/v1/images`)
MAX_DRIVE_FILE_SIZE_BYTES = 200 * 1024 * 1024  # 200 MB Cloud Drive upload cap
MAX_DRIVE_FILE_NAME_LENGTH = 250  # Feishu Cloud Drive filename character limit

_URL_PATH_RE = re.compile(r"^/(docx|docs|wiki)/([A-Za-z0-9_-]+)(?:/.*)?$")
_RAW_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{6,128}$")
_CODE_FENCE_STRIP_RE = re.compile(r"^\s*```[^\n]*\n(.*?)\n```\s*$", re.DOTALL)


def parse_doc_target(raw: str) -> DocRef:
    """Parse a Feishu/Lark Docx or Wiki URL, or a raw Docx document ID, into a DocRef."""
    cleaned = raw.strip()
    if cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise DocumentAccessError("Document target cannot be empty.")

    if "://" in cleaned or "/" in cleaned:
        candidate = cleaned if "://" in cleaned else f"https://{cleaned}"
        parsed = urlparse(candidate)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise DocumentAccessError(f"Invalid Feishu document URL: {raw!r}")

        match = _URL_PATH_RE.match(parsed.path.rstrip("/") or "/")
        if not match:
            raise DocumentAccessError(
                f"Unsupported Feishu document URL (expected /docx/<id>, /docs/<id>, or /wiki/<token>): {raw!r}"
            )
        kind, token = match.group(1), match.group(2)
        if kind == "wiki":
            return DocRef(
                raw_target=cleaned,
                target_type="wiki",
                token=token,
                document_id=None,
                url=cleaned,
            )
        return DocRef(
            raw_target=cleaned,
            target_type="docx",
            token=token,
            document_id=token,
            url=cleaned,
        )

    if not _RAW_TOKEN_RE.match(cleaned):
        raise DocumentAccessError(
            f"Invalid document target '{raw}': expected a configured alias, Feishu URL, or Docx token."
        )

    return DocRef(
        raw_target=cleaned,
        target_type="docx",
        token=cleaned,
        document_id=cleaned,
        url=None,
    )


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    suffix = "\n\n...[truncated]"
    if max_chars <= len(suffix):
        return text[:max_chars]
    budget = max_chars - len(suffix)
    cut = text.rfind("\n", 0, budget)
    if cut < budget // 2:
        cut = budget
    return text[:cut].rstrip() + suffix


def _group_contiguous_indices(indices: list[int]) -> list[tuple[int, int]]:
    """Group sorted unique child indices into half-open `(start, end)` ranges."""
    if not indices:
        return []
    ordered = sorted(set(indices))
    ranges: list[tuple[int, int]] = []
    start = ordered[0]
    prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append((start, prev + 1))
            start = idx
            prev = idx
    ranges.append((start, prev + 1))
    return ranges


def _block_depth(block_id: str, by_id: dict[str, dict[str, Any]]) -> int:
    depth = 0
    seen: set[str] = set()
    cur = block_id
    while cur and cur not in seen:
        seen.add(cur)
        blk = by_id.get(cur)
        if blk is None:
            break
        parent_id = blk.get("parent_id")
        if not parent_id or parent_id not in by_id:
            break
        depth += 1
        cur = parent_id
    return depth


class FeishuDocService(FeishuSheetsMixin):
    """High-level Feishu Docx/Wiki/Sheets service with write-policy guards and safe two-phase edits."""

    def __init__(self, client: FeishuClientProtocol, settings: Settings) -> None:
        self.client = client
        self.settings = settings

    # ------------------------------------------------------------------
    # Discovery & Resolution
    # ------------------------------------------------------------------
    def list_configured_docs(self) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        default_alias = self.settings.docs.default
        for alias, entry in self.settings.docs.items.items():
            result.append(
                {
                    "alias": alias,
                    "target": entry.target,
                    "description": entry.description,
                    "default": "true" if alias == default_alias else "false",
                }
            )
        return result

    def resolve_doc(self, target_or_alias: str) -> DocRef:
        raw = target_or_alias.strip()
        if not raw:
            raw = self.settings.get_default_doc_alias().strip()
            if not raw:
                raise DocumentAccessError(
                    "No document target provided and no default document alias is configured."
                )

        alias: str | None = None
        target_str = raw
        entry = self.settings.get_doc_entry(raw)
        if entry is not None:
            alias = raw
            target_str = entry.target

        parsed = parse_doc_target(target_str)

        if parsed.target_type == "wiki":
            node = self.client.resolve_wiki_node(parsed.token)
            obj_type = str(node.get("obj_type") or "").lower()
            if obj_type != "docx":
                raise DocumentAccessError(
                    f"Wiki node '{parsed.token}' points to unsupported object type "
                    f"'{obj_type or 'unknown'}'; only 'docx' documents are supported."
                )
            obj_token = str(node.get("obj_token") or "").strip()
            if not obj_token:
                raise DocumentAccessError(
                    f"Wiki node '{parsed.token}' did not return a valid obj_token."
                )
            return parsed.model_copy(
                update={
                    "alias": alias,
                    "raw_target": raw,
                    "document_id": obj_token,
                    "title": node.get("title") or parsed.title,
                }
            )

        return parsed.model_copy(
            update={
                "alias": alias,
                "raw_target": raw,
            }
        )

    def _is_document_id_configured(
        self,
        document_id: str | None,
        *,
        token: str | None = None,
    ) -> bool:
        if not document_id and not token:
            return False
        for entry in self.settings.docs.items.values():
            try:
                parsed = parse_doc_target(entry.target)
            except DocumentAccessError:
                continue
            if token and parsed.token == token:
                return True
            if document_id and parsed.document_id == document_id:
                return True
            if parsed.target_type == "wiki" and document_id:
                try:
                    node = self.client.resolve_wiki_node(parsed.token)
                except Exception:
                    continue
                if (
                    str(node.get("obj_type") or "").lower() == "docx"
                    and str(node.get("obj_token") or "") == document_id
                ):
                    return True
        return False

    def _ensure_write_allowed(self, target_or_alias: str, resolved: DocRef) -> None:
        if not self.settings.docs.restrict_writes_to_configured:
            return
        if resolved.alias is not None and resolved.alias in self.settings.docs.items:
            return
        if self._is_document_id_configured(resolved.document_id, token=resolved.token):
            return
        raise AuthorizationError(
            f"Write blocked: '{target_or_alias}' (document_id={resolved.document_id}) "
            "is not in configured docs.items while docs.restrict_writes_to_configured is enabled."
        )

    def _ensure_write_allowed_for_document_id(self, document_id: str) -> None:
        if not self.settings.docs.restrict_writes_to_configured:
            return
        if self._is_document_id_configured(document_id):
            return
        raise AuthorizationError(
            f"Write blocked: document_id '{document_id}' is not in configured docs.items "
            "while docs.restrict_writes_to_configured is enabled."
        )

    @staticmethod
    def _require_document_id(ref: DocRef) -> str:
        if not ref.document_id:
            raise DocumentAccessError(f"Could not resolve document_id for '{ref.raw_target}'.")
        return ref.document_id

    @staticmethod
    def _make_doc_label(ref: DocRef, meta: dict[str, Any]) -> str:
        title = str(meta.get("title") or ref.title or "").strip()
        doc_id = ref.document_id or ref.token
        if ref.alias and title:
            return f"{ref.alias} ({title})"
        if ref.alias:
            return f"{ref.alias} ({doc_id})"
        return title or doc_id

    # ------------------------------------------------------------------
    # Read & Outline
    # ------------------------------------------------------------------
    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent:
        ref = self.resolve_doc(target_or_alias)
        doc_id = self._require_document_id(ref)
        meta = self.client.get_document_meta(doc_id)
        blocks = self.client.list_document_blocks(doc_id)
        raw_text = self.client.get_document_raw_content(doc_id)
        markdown = docx_blocks_to_markdown(blocks)
        summaries = summarize_blocks(blocks)

        return DocContent(
            document_id=doc_id,
            title=str(meta.get("title") or ref.title or ""),
            revision_id=meta.get("revision_id"),
            markdown=_truncate_text(markdown, max_chars),
            raw_text=_truncate_text(raw_text, max_chars),
            blocks=summaries,
        )

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        doc_id = self._require_document_id(ref)
        meta = self.client.get_document_meta(doc_id)
        blocks = self.client.list_document_blocks(doc_id)
        summaries = summarize_blocks(blocks)
        headings = [s.model_dump() for s in summaries if 3 <= s.block_type <= 11]

        return {
            "document_id": doc_id,
            "alias": ref.alias,
            "title": str(meta.get("title") or ref.title or ""),
            "revision_id": meta.get("revision_id"),
            "total_blocks": len(summaries),
            "headings": headings,
            "blocks": [s.model_dump() for s in summaries],
        }

    # ------------------------------------------------------------------
    # Low-Risk Writes (Append & Image Upload)
    # ------------------------------------------------------------------
    def _insert_docx_blocks(
        self,
        document_id: str,
        parent_block_id: str,
        blocks: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]:
        """Insert a mixed sequence of flat blocks and native table blocks while preserving order."""
        if not blocks:
            return []

        created_all: list[dict[str, Any]] = []
        pending_flat: list[dict[str, Any]] = []
        current_index = index
        table_seq = 0

        def _flush_flat() -> None:
            nonlocal current_index
            if not pending_flat:
                return
            batch = list(pending_flat)
            pending_flat.clear()
            batch_created = self.client.create_block_children(
                document_id,
                parent_block_id,
                batch,
                index=current_index,
            )
            created_all.extend(batch_created)
            if current_index >= 0:
                current_index += len(batch_created) if batch_created else len(batch)

        for blk in blocks:
            if blk.get("block_type") == 31 and isinstance(blk.get("table_rows"), list):
                _flush_flat()
                descendant_fn = getattr(self.client, "create_block_descendant", None)
                if not callable(descendant_fn):
                    raise DocumentAccessError(
                        "Feishu client does not support nested table block creation."
                    )
                try:
                    payloads = build_table_descendant_payloads(
                        blk,
                        id_prefix=f"tbl_{table_seq}",
                    )
                except ValueError as exc:
                    raise DocumentAccessError(f"Invalid Markdown table block: {exc}") from exc
                table_seq += 1
                for children_id, descendants in payloads:
                    table_created = descendant_fn(
                        document_id,
                        parent_block_id,
                        children_id,
                        descendants,
                        index=current_index,
                    )
                    created_all.extend(table_created)
                    if current_index >= 0:
                        current_index += (
                            len(table_created) if table_created else len(children_id)
                        )
            else:
                pending_flat.append(blk)

        _flush_flat()
        return created_all

    def append_markdown(
        self,
        target_or_alias: str,
        markdown: str,
        *,
        parent_block_id: str | None = None,
        after_block_id: str | None = None,
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        self._ensure_write_allowed(target_or_alias, ref)
        doc_id = self._require_document_id(ref)

        new_blocks = markdown_to_docx_blocks(markdown)
        if not new_blocks:
            raise DocumentAccessError("Markdown content produced no valid Feishu document blocks.")

        clean_parent = (parent_block_id or "").strip() or None
        clean_after = (after_block_id or "").strip() or None

        if clean_after is not None:
            blocks = self.client.list_document_blocks(doc_id)
            by_id = {b["block_id"]: b for b in blocks if b.get("block_id")}
            anchor = by_id.get(clean_after)
            if anchor is None:
                raise DocumentAccessError(
                    f"Anchor block '{clean_after}' not found in document '{doc_id}'."
                )
            if anchor.get("block_type") == 1 or clean_after == doc_id:
                raise DocumentAccessError(
                    "Cannot insert after the root page block; omit after_block_id to append to root."
                )
            resolved_parent = str(anchor.get("parent_id") or doc_id)
            if clean_parent is not None and clean_parent != resolved_parent:
                raise DocumentAccessError(
                    f"Anchor block '{clean_after}' belongs to parent '{resolved_parent}', "
                    f"not '{clean_parent}'."
                )
            parent_blk = by_id.get(resolved_parent)
            if parent_blk is None:
                raise DocumentAccessError(
                    f"Parent block '{resolved_parent}' not found in document '{doc_id}'."
                )
            siblings = list(parent_blk.get("children") or [])
            if clean_after not in siblings:
                raise DocumentAccessError(
                    f"Anchor block '{clean_after}' is not present in parent '{resolved_parent}' children."
                )
            target_parent_id = resolved_parent
            insert_index = siblings.index(clean_after) + 1
        else:
            target_parent_id = clean_parent or doc_id
            insert_index = -1

        created = self._insert_docx_blocks(
            doc_id,
            target_parent_id,
            new_blocks,
            index=insert_index,
        )
        return {
            "status": "ok",
            "document_id": doc_id,
            "alias": ref.alias,
            "parent_block_id": target_parent_id,
            "index": insert_index,
            "created_count": len(created),
            "created_block_ids": [str(b.get("block_id") or "") for b in created],
        }

    def upload_image_to_doc(
        self,
        target_or_alias: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        parent_block_id: str | None = None,
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        self._ensure_write_allowed(target_or_alias, ref)
        doc_id = self._require_document_id(ref)

        img_path = Path(local_image_path).expanduser().resolve()
        if not img_path.is_file():
            raise DocumentAccessError(f"Image file not found: {local_image_path}")

        size_bytes = img_path.stat().st_size
        if size_bytes <= 0:
            raise DocumentAccessError(f"Image file is empty: {local_image_path}")
        if size_bytes > MAX_IMAGE_SIZE_BYTES:
            raise DocumentAccessError(
                f"Image file exceeds 20MB Feishu limit ({size_bytes} bytes): {local_image_path}"
            )

        file_bytes = img_path.read_bytes()
        target_parent = (parent_block_id or "").strip() or doc_id

        # Step 1: Create empty image block (block_type=27)
        created = self.client.create_block_children(
            doc_id,
            target_parent,
            [{"block_type": 27, "image": {}}],
            index=-1,
        )
        if not created or not created[0].get("block_id"):
            raise DocumentAccessError("Failed to create empty image block in Feishu document.")
        image_block_id = str(created[0]["block_id"])

        # Step 2: Upload image bytes bound to image_block_id
        file_token = self.client.upload_media_for_docx_image(
            image_block_id,
            img_path.name,
            file_bytes,
        )

        # Step 3: Patch image block with uploaded file_token
        self.client.replace_image_block(doc_id, image_block_id, file_token)

        # Step 4: Optional caption text block
        caption_block_id: str | None = None
        clean_caption = (caption or "").strip()
        if clean_caption:
            caption_elements = markdown_inline_to_elements(clean_caption)
            if not caption_elements:
                caption_elements = [{"text_run": {"content": clean_caption}}]
            caption_created = self.client.create_block_children(
                doc_id,
                target_parent,
                [{"block_type": 2, "text": {"elements": caption_elements}}],
                index=-1,
            )
            if caption_created and caption_created[0].get("block_id"):
                caption_block_id = str(caption_created[0]["block_id"])

        return {
            "status": "ok",
            "document_id": doc_id,
            "alias": ref.alias,
            "parent_block_id": target_parent,
            "image_block_id": image_block_id,
            "file_token": file_token,
            "file_name": img_path.name,
            "size_bytes": size_bytes,
            "caption_block_id": caption_block_id,
        }

    def send_image_to_chat(
        self,
        chat_id: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> dict[str, Any]:
        """Upload a local raster image via Feishu IM and send it into a Feishu chat or thread."""
        target_chat_id = (chat_id or "").strip()
        if not target_chat_id:
            raise DocumentAccessError("Target chat_id cannot be empty.")

        img_path = Path(local_image_path).expanduser().resolve()
        if not img_path.is_file():
            raise DocumentAccessError(f"Image file not found: {local_image_path}")

        size_bytes = img_path.stat().st_size
        if size_bytes <= 0:
            raise DocumentAccessError(f"Image file is empty: {local_image_path}")
        if size_bytes > MAX_IM_IMAGE_SIZE_BYTES:
            raise DocumentAccessError(
                f"Image file exceeds 10MB Feishu IM limit ({size_bytes} bytes): {local_image_path}"
            )

        file_bytes = img_path.read_bytes()
        upload_fn = getattr(self.client, "upload_im_image", None)
        send_img_fn = getattr(self.client, "send_image_message", None)
        if not callable(upload_fn) or not callable(send_img_fn):
            raise DocumentAccessError("Feishu client does not support IM image uploads.")

        image_key = str(upload_fn(file_bytes, image_type="message"))
        message_id = str(
            send_img_fn(
                target_chat_id,
                image_key,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
            )
        )

        caption_message_id: str | None = None
        clean_caption = (caption or "").strip()
        if clean_caption:
            caption_message_id = self.client.send_text_message(
                target_chat_id,
                clean_caption,
                reply_to_message_id=reply_to_message_id,
                reply_in_thread=reply_in_thread,
            )

        return {
            "status": "ok",
            "chat_id": target_chat_id,
            "image_key": image_key,
            "message_id": message_id,
            "caption_message_id": caption_message_id,
            "file_name": img_path.name,
            "size_bytes": size_bytes,
            "reply_in_thread": reply_in_thread,
        }

    # ------------------------------------------------------------------
    # High-Risk Writes (Prepare -> Approve -> Execute)
    # ------------------------------------------------------------------
    def prepare_replace_block(
        self,
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        self._ensure_write_allowed(target_or_alias, ref)
        doc_id = self._require_document_id(ref)

        clean_block_id = block_id.strip()
        if not clean_block_id:
            raise DocumentAccessError("block_id cannot be empty.")

        meta = self.client.get_document_meta(doc_id)
        blocks = self.client.list_document_blocks(doc_id)
        target_blk = next((b for b in blocks if b.get("block_id") == clean_block_id), None)
        if target_blk is None:
            raise DocumentAccessError(
                f"Block '{clean_block_id}' not found in document '{doc_id}'."
            )

        block_type = target_blk.get("block_type")
        if not isinstance(block_type, int) or block_type not in EDITABLE_TEXT_BLOCK_FIELDS:
            type_name = BLOCK_TYPE_NAMES.get(int(block_type or 0), str(block_type))
            raise DocumentAccessError(
                f"Block '{clean_block_id}' (type={type_name}) is not text-editable."
            )

        field_name = EDITABLE_TEXT_BLOCK_FIELDS[block_type]
        if block_type == 14:
            # Code block: preserve literal text, stripping outer markdown fence if supplied
            code_text = new_markdown.replace("\r\n", "\n").replace("\r", "\n")
            fence_match = _CODE_FENCE_STRIP_RE.match(code_text)
            code_text = fence_match.group(1) if fence_match else code_text.strip("\n")
            if not code_text.strip():
                raise DocumentAccessError("Replacement code content cannot be empty.")
            new_elements = [{"text_run": {"content": code_text}}]
        else:
            cleaned_md = new_markdown.strip()
            if not cleaned_md:
                raise DocumentAccessError("Replacement Markdown content cannot be empty.")
            new_elements = markdown_inline_to_elements(cleaned_md)
            if not new_elements:
                raise DocumentAccessError("Replacement Markdown produced no valid text elements.")

        preview_before = docx_blocks_to_markdown([target_blk]) or extract_block_plain_text(
            target_blk
        )
        simulated_blk = copy.deepcopy(target_blk)
        simulated_blk.setdefault(field_name, {})["elements"] = copy.deepcopy(new_elements)
        preview_after = docx_blocks_to_markdown([simulated_blk]) or extract_block_plain_text(
            simulated_blk
        )

        doc_label = self._make_doc_label(ref, meta)
        type_name = BLOCK_TYPE_NAMES.get(block_type, str(block_type))

        return {
            "action_type": "replace_block",
            "document_id": doc_id,
            "doc_label": doc_label,
            "summary": f"Replace block {clean_block_id} ({type_name})",
            "preview_before": preview_before,
            "preview_after": preview_after,
            "payload": {
                "document_id": doc_id,
                "block_id": clean_block_id,
                "block_type": block_type,
                "expected_before_text": extract_block_plain_text(target_blk),
                "elements": new_elements,
                "new_markdown": new_markdown,
                "revision_id": meta.get("revision_id"),
            },
        }

    def prepare_delete_blocks(
        self,
        target_or_alias: str,
        block_ids: list[str],
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        self._ensure_write_allowed(target_or_alias, ref)
        doc_id = self._require_document_id(ref)

        unique_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in block_ids:
            bid = raw_id.strip()
            if bid and bid not in seen:
                seen.add(bid)
                unique_ids.append(bid)
        if not unique_ids:
            raise DocumentAccessError("At least one block_id must be provided for deletion.")

        meta = self.client.get_document_meta(doc_id)
        blocks = self.client.list_document_blocks(doc_id)
        by_id = {b["block_id"]: b for b in blocks if b.get("block_id")}

        expected_blocks: dict[str, dict[str, Any]] = {}
        preview_lines: list[str] = []

        for bid in unique_ids:
            blk = by_id.get(bid)
            if blk is None:
                raise DocumentAccessError(f"Block '{bid}' not found in document '{doc_id}'.")
            if blk.get("block_type") == 1 or bid == doc_id:
                raise DocumentAccessError(f"Refusing to delete root page block '{bid}'.")
            parent_id = str(blk.get("parent_id") or "")
            parent_blk = by_id.get(parent_id)
            if parent_blk is None or bid not in (parent_blk.get("children") or []):
                raise DocumentAccessError(
                    f"Block '{bid}' cannot be located in its parent's children list."
                )

            plain = extract_block_plain_text(blk)
            rendered = docx_blocks_to_markdown([blk]) or plain or f"[{BLOCK_TYPE_NAMES.get(int(blk.get('block_type') or 0), 'block')}]"
            preview_lines.append(f"- [{bid}] {rendered}")
            expected_blocks[bid] = {
                "parent_id": parent_id,
                "block_type": blk.get("block_type"),
                "text": plain,
            }

        doc_label = self._make_doc_label(ref, meta)
        return {
            "action_type": "delete_blocks",
            "document_id": doc_id,
            "doc_label": doc_label,
            "summary": f"Delete {len(unique_ids)} block(s): {', '.join(unique_ids)}",
            "preview_before": "\n".join(preview_lines),
            "preview_after": "(deleted)",
            "payload": {
                "document_id": doc_id,
                "block_ids": unique_ids,
                "expected_blocks": expected_blocks,
                "revision_id": meta.get("revision_id"),
            },
        }

    def execute_approved_action(self, approval: PendingApproval) -> dict[str, Any]:
        payload = approval.payload or {}
        if approval.action_type == "move_drive_file":
            return self._execute_move_drive_file(payload)
        if approval.action_type == "delete_drive_file":
            return self._execute_delete_drive_file(payload)
        if approval.action_type == "delete_sheet_tab":
            return self._execute_delete_sheet_tab(payload)
        if approval.action_type == "delete_sheet_dimension":
            return self._execute_delete_sheet_dimension(payload)

        doc_id = str(payload.get("document_id") or approval.document_id).strip()
        if not doc_id:
            raise DocumentAccessError("Approval is missing target document_id.")

        self._ensure_write_allowed_for_document_id(doc_id)

        if approval.action_type == "replace_block":
            return self._execute_replace_block(doc_id, payload)
        if approval.action_type == "delete_blocks":
            return self._execute_delete_blocks(doc_id, payload)

        raise DocumentAccessError(f"Unsupported approval action_type: {approval.action_type!r}")

    # ------------------------------------------------------------------
    # Cloud Drive & Wiki Space Management
    # ------------------------------------------------------------------
    def get_drive_root(self) -> dict[str, Any]:
        return dict(self.client.get_drive_root_meta())

    def list_drive_files(
        self,
        folder_token: str = "",
        *,
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        return dict(
            self.client.list_drive_files(
                folder_token=folder_token,
                page_size=page_size,
                page_token=page_token,
            )
        )

    def search_drive_docs(
        self,
        query: str,
        *,
        doc_types: list[str] | None = None,
        count: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        clean = (query or "").strip()
        if not clean:
            raise DocumentAccessError("query cannot be empty.")
        return dict(
            self.client.search_drive_docs(
                clean,
                doc_types=doc_types,
                count=count,
                offset=offset,
            )
        )

    def create_drive_folder(
        self,
        name: str,
        *,
        parent_folder_token: str = "",
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise DocumentAccessError("Folder name cannot be empty.")
        target_parent = (parent_folder_token or "").strip()
        if not target_parent:
            root = self.client.get_drive_root_meta()
            target_parent = str(root.get("token") or "").strip()
            if not target_parent:
                raise DocumentAccessError(
                    "Could not resolve My Space root folder token; provide parent_folder_token explicitly."
                )
        created = self.client.create_drive_folder(clean_name, target_parent)
        return {
            "status": "ok",
            "name": clean_name,
            "parent_folder_token": target_parent,
            "token": created.get("token", ""),
            "url": created.get("url", ""),
        }

    def upload_file_to_drive(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        file_name: str = "",
    ) -> dict[str, Any]:
        """Upload a local file directly into a Feishu Cloud Drive folder."""
        file_path = Path(local_file_path).expanduser().resolve()
        if not file_path.is_file():
            raise DocumentAccessError(f"Local file not found: {local_file_path}")

        size_bytes = file_path.stat().st_size
        if size_bytes <= 0:
            raise DocumentAccessError(f"Local file is empty: {local_file_path}")
        if size_bytes > MAX_DRIVE_FILE_SIZE_BYTES:
            raise DocumentAccessError(
                f"Local file exceeds 200MB upload limit ({size_bytes} bytes): {local_file_path}"
            )

        remote_name = (file_name or "").strip() or file_path.name
        if (
            not remote_name
            or remote_name in {".", ".."}
            or "/" in remote_name
            or "\\" in remote_name
            or "\x00" in remote_name
        ):
            raise DocumentAccessError(f"Invalid Feishu Drive file_name: {remote_name!r}")
        if len(remote_name) > MAX_DRIVE_FILE_NAME_LENGTH:
            raise DocumentAccessError(
                f"Feishu Drive file_name exceeds {MAX_DRIVE_FILE_NAME_LENGTH} characters: {remote_name!r}"
            )

        target_folder = (folder_token or "").strip()
        if not target_folder:
            root = self.client.get_drive_root_meta()
            target_folder = str(root.get("token") or "").strip()
            if not target_folder:
                raise DocumentAccessError(
                    "Could not resolve My Space root folder token; provide folder_token explicitly."
                )

        upload_fn = getattr(self.client, "upload_file_to_drive", None)
        if not callable(upload_fn):
            raise DocumentAccessError("Feishu client does not support Cloud Drive file uploads.")

        file_bytes = file_path.read_bytes()
        uploaded = dict(upload_fn(target_folder, remote_name, file_bytes))
        file_token = str(uploaded.get("file_token") or "").strip()
        if not file_token:
            raise DocumentAccessError("Feishu upload_file_to_drive did not return a file_token.")

        url = str(uploaded.get("url") or "").strip()
        if not url:
            host = "my.larksuite.com" if self.settings.feishu.domain == "lark" else "my.feishu.cn"
            url = f"https://{host}/file/{file_token}"

        return {
            "status": "ok",
            "file_token": file_token,
            "file_name": remote_name,
            "folder_token": target_folder,
            "size_bytes": size_bytes,
            "url": url,
        }

    def create_docx(
        self,
        title: str,
        *,
        folder_token: str = "",
        initial_markdown: str = "",
    ) -> dict[str, Any]:
        clean_title = (title or "").strip()
        if not clean_title:
            raise DocumentAccessError("Document title cannot be empty.")
        doc = self.client.create_docx(clean_title, folder_token=folder_token.strip())
        doc_id = str(doc.get("document_id") or "").strip()
        if not doc_id:
            raise DocumentAccessError("Feishu create_docx did not return a document_id.")
        created_blocks = 0
        if (initial_markdown or "").strip():
            blocks = markdown_to_docx_blocks(initial_markdown)
            if blocks:
                created = self._insert_docx_blocks(doc_id, doc_id, blocks, index=-1)
                created_blocks = len(created)
        return {
            "status": "ok",
            "document_id": doc_id,
            "title": doc.get("title") or clean_title,
            "revision_id": doc.get("revision_id"),
            "folder_token": folder_token.strip(),
            "created_blocks": created_blocks,
        }

    def list_wiki_spaces(
        self,
        *,
        page_size: int = 20,
        page_token: str = "",
    ) -> dict[str, Any]:
        return dict(self.client.list_wiki_spaces(page_size=page_size, page_token=page_token))

    def list_wiki_nodes(
        self,
        space_id: str,
        *,
        parent_node_token: str = "",
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        clean_space = (space_id or "").strip()
        if not clean_space:
            raise DocumentAccessError("space_id cannot be empty.")
        return dict(
            self.client.list_wiki_nodes(
                clean_space,
                parent_node_token=parent_node_token,
                page_size=page_size,
                page_token=page_token,
            )
        )

    def prepare_move_drive_file(
        self,
        file_token: str,
        file_type: str,
        target_folder_token: str,
        *,
        file_name: str = "",
        target_folder_name: str = "",
    ) -> dict[str, Any]:
        clean_file = (file_token or "").strip()
        clean_type = (file_type or "").strip().lower()
        clean_target = (target_folder_token or "").strip()
        if not clean_file or not clean_type or not clean_target:
            raise DocumentAccessError("file_token, file_type, and target_folder_token are required.")
        valid_types = {"doc", "docx", "sheet", "bitable", "mindnote", "file", "folder", "slides"}
        if clean_type not in valid_types:
            raise DocumentAccessError(
                f"Unsupported file_type '{clean_type}'. Supported: {', '.join(sorted(valid_types))}."
            )
        label = f"{file_name} ({clean_file})" if file_name else clean_file
        dest_label = f"{target_folder_name} ({clean_target})" if target_folder_name else clean_target
        return {
            "action_type": "move_drive_file",
            "document_id": clean_file,
            "doc_label": label,
            "summary": f"移动云盘 {clean_type} `{label}` 到文件夹 `{dest_label}`",
            "preview_before": f"文件: {label} (type={clean_type})",
            "preview_after": f"目标文件夹: {dest_label}",
            "payload": {
                "file_token": clean_file,
                "file_type": clean_type,
                "target_folder_token": clean_target,
                "file_name": file_name,
                "target_folder_name": target_folder_name,
            },
        }

    def prepare_delete_drive_file(
        self,
        file_token: str,
        file_type: str,
        *,
        file_name: str = "",
    ) -> dict[str, Any]:
        clean_file = (file_token or "").strip()
        clean_type = (file_type or "").strip().lower()
        if not clean_file or not clean_type:
            raise DocumentAccessError("file_token and file_type are required.")
        valid_types = {
            "doc",
            "docx",
            "sheet",
            "bitable",
            "mindnote",
            "file",
            "folder",
            "slides",
            "shortcut",
        }
        if clean_type not in valid_types:
            raise DocumentAccessError(
                f"Unsupported file_type '{clean_type}'. Supported: {', '.join(sorted(valid_types))}."
            )
        label = f"{file_name} ({clean_file})" if file_name else clean_file
        return {
            "action_type": "delete_drive_file",
            "document_id": clean_file,
            "doc_label": label,
            "summary": f"删除云盘 {clean_type} `{label}`（移入回收站）",
            "preview_before": f"待删除文件: {label} (type={clean_type})",
            "preview_after": "(移入飞书云空间回收站)",
            "payload": {
                "file_token": clean_file,
                "file_type": clean_type,
                "file_name": file_name,
            },
        }

    def _execute_move_drive_file(self, payload: dict[str, Any]) -> dict[str, Any]:
        file_token = str(payload.get("file_token") or "").strip()
        file_type = str(payload.get("file_type") or "").strip()
        target_folder_token = str(payload.get("target_folder_token") or "").strip()
        if not file_token or not file_type or not target_folder_token:
            raise DocumentAccessError("Invalid move_drive_file approval payload.")
        resp = self.client.move_drive_file(file_token, file_type, target_folder_token)
        return {
            "status": "executed",
            "action_type": "move_drive_file",
            "file_token": file_token,
            "file_type": file_type,
            "target_folder_token": target_folder_token,
            "task_id": resp.get("task_id", ""),
        }

    def _execute_delete_drive_file(self, payload: dict[str, Any]) -> dict[str, Any]:
        file_token = str(payload.get("file_token") or "").strip()
        file_type = str(payload.get("file_type") or "").strip()
        if not file_token or not file_type:
            raise DocumentAccessError("Invalid delete_drive_file approval payload.")
        resp = self.client.delete_drive_file(file_token, file_type)
        return {
            "status": "executed",
            "action_type": "delete_drive_file",
            "file_token": file_token,
            "file_type": file_type,
            "task_id": resp.get("task_id", ""),
        }

    def _execute_replace_block(
        self,
        doc_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        block_id = str(payload.get("block_id") or "").strip()
        elements = payload.get("elements")
        if not block_id or not isinstance(elements, list) or not elements:
            raise DocumentAccessError("Invalid replace_block approval payload.")

        blocks = self.client.list_document_blocks(doc_id)
        current_blk = next((b for b in blocks if b.get("block_id") == block_id), None)
        if current_blk is None:
            raise DocumentAccessError(
                f"Stale approval: block '{block_id}' no longer exists in document '{doc_id}'."
            )

        block_type = current_blk.get("block_type")
        if not isinstance(block_type, int) or block_type not in EDITABLE_TEXT_BLOCK_FIELDS:
            raise DocumentAccessError(
                f"Stale approval: block '{block_id}' is no longer text-editable."
            )

        if "expected_before_text" in payload:
            current_text = extract_block_plain_text(current_blk)
            if current_text != payload["expected_before_text"]:
                raise DocumentAccessError(
                    f"Stale approval: block '{block_id}' was modified after the approval was staged."
                )

        updated = self.client.update_block_text(doc_id, block_id, elements)
        return {
            "status": "executed",
            "action_type": "replace_block",
            "document_id": doc_id,
            "block_id": block_id,
            "updated_block": updated,
        }

    def _execute_delete_blocks(
        self,
        doc_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        block_ids = payload.get("block_ids")
        if not isinstance(block_ids, list) or not block_ids:
            raise DocumentAccessError("Invalid delete_blocks approval payload: missing block_ids.")
        expected_blocks = payload.get("expected_blocks")
        if not isinstance(expected_blocks, dict):
            expected_blocks = {}

        blocks = self.client.list_document_blocks(doc_id)
        by_id = {b["block_id"]: b for b in blocks if b.get("block_id")}

        # Validate EVERY target block before deleting anything (fail-closed on stale state)
        target_set = {str(bid) for bid in block_ids}
        parent_to_indices: dict[str, list[int]] = {}

        for raw_bid in block_ids:
            bid = str(raw_bid)
            blk = by_id.get(bid)
            if blk is None:
                raise DocumentAccessError(
                    f"Stale approval: block '{bid}' no longer exists in document '{doc_id}'."
                )
            if blk.get("block_type") == 1 or bid == doc_id:
                raise DocumentAccessError(f"Refusing to delete root page block '{bid}'.")

            parent_id = str(blk.get("parent_id") or "")
            exp = expected_blocks.get(bid)
            if isinstance(exp, dict):
                if exp.get("parent_id") and exp["parent_id"] != parent_id:
                    raise DocumentAccessError(
                        f"Stale approval: block '{bid}' moved from parent '{exp['parent_id']}' "
                        f"to '{parent_id}'."
                    )
                if "text" in exp and extract_block_plain_text(blk) != exp["text"]:
                    raise DocumentAccessError(
                        f"Stale approval: block '{bid}' was modified after the approval was staged."
                    )

            parent_blk = by_id.get(parent_id)
            children_ids = list((parent_blk or {}).get("children") or [])
            if parent_blk is None or bid not in children_ids:
                raise DocumentAccessError(
                    f"Stale approval: block '{bid}' is no longer in parent '{parent_id}' children."
                )

            # Skip explicitly deleting a descendant whose ancestor is already being deleted
            anc = parent_id
            ancestor_deleted = False
            visited_anc: set[str] = set()
            while anc and anc not in visited_anc:
                visited_anc.add(anc)
                if anc in target_set:
                    ancestor_deleted = True
                    break
                anc = str((by_id.get(anc) or {}).get("parent_id") or "")
            if ancestor_deleted:
                continue

            idx = children_ids.index(bid)
            parent_to_indices.setdefault(parent_id, []).append(idx)

        # Delete deeper parents first, and within each parent delete contiguous ranges descending
        ordered_parents = sorted(
            parent_to_indices.keys(),
            key=lambda pid: _block_depth(pid, by_id),
            reverse=True,
        )

        deleted_ranges: list[dict[str, Any]] = []
        for parent_id in ordered_parents:
            ranges = _group_contiguous_indices(parent_to_indices[parent_id])
            for start_idx, end_idx in reversed(ranges):
                self.client.delete_block_children(doc_id, parent_id, start_idx, end_idx)
                deleted_ranges.append(
                    {
                        "parent_block_id": parent_id,
                        "start_index": start_idx,
                        "end_index": end_idx,
                    }
                )

        return {
            "status": "executed",
            "action_type": "delete_blocks",
            "document_id": doc_id,
            "deleted_block_ids": [str(bid) for bid in block_ids],
            "deleted_count": len(block_ids),
            "deleted_ranges": deleted_ranges,
        }
