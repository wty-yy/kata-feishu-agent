"""Shared pytest fixtures and reusable in-memory fakes for feishu-agent tests."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import pytest

from feishu_agent.config import (
    AgyConfig,
    AppConfig,
    DocEntry,
    DocsConfig,
    FeishuConfig,
    SecretsConfig,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
)
from feishu_agent.exceptions import FeishuAPIError
from feishu_agent.storage.store import StateStore


class FakeFeishuClient:
    """In-memory Feishu Open Platform client implementing FeishuClientProtocol for tests."""

    def __init__(self) -> None:
        self.sent_messages: list[dict[str, Any]] = []
        self.updated_cards: list[dict[str, Any]] = []
        self.deleted_messages: list[str] = []
        self.resources: dict[tuple[str, str, str], bytes] = {}
        self.wiki_nodes: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, dict[str, Any]] = {}
        self.blocks: dict[str, list[dict[str, Any]]] = {}
        self.uploaded_media: list[dict[str, Any]] = []
        self.drive_root_token: str = "fldcnRoot001"
        self.drive_files: dict[str, dict[str, Any]] = {
            "doxcnDiary123": {
                "token": "doxcnDiary123",
                "name": "2026 日记",
                "type": "docx",
                "parent_token": "fldcnRoot001",
                "url": "https://example.feishu.cn/docx/doxcnDiary123",
            }
        }
        self.wiki_spaces: list[dict[str, Any]] = [
            {"space_id": "spc_001", "name": "个人知识库", "space_type": "person"}
        ]
        self.wiki_space_nodes: dict[str, list[dict[str, Any]]] = {
            "spc_001": [
                {
                    "space_id": "spc_001",
                    "node_token": "wikcnWeekly456",
                    "obj_token": "doxcnWeekly789",
                    "obj_type": "docx",
                    "title": "周报汇总",
                    "parent_node_token": "",
                }
            ]
        }
        self.import_tasks: dict[str, dict[str, Any]] = {}
        self.import_poll_counts: dict[str, int] = {}
        self.import_polls_before_done: int = 1
        self.spreadsheets: dict[str, dict[str, Any]] = {}
        self.sheet_tabs: dict[str, list[dict[str, Any]]] = {}
        self.sheet_values: dict[tuple[str, str], list[list[Any]]] = {}
        self.sheet_styles: list[dict[str, Any]] = []
        self.sheet_merges: list[dict[str, Any]] = []
        self.sheet_dim_ops: list[dict[str, Any]] = []
        self.sheet_filters: dict[tuple[str, str], dict[str, Any]] = {}
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    def seed_document(
        self,
        document_id: str,
        *,
        title: str = "Test Doc",
        blocks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.documents[document_id] = {
            "document_id": document_id,
            "title": title,
            "revision_id": 1,
        }
        root_children = [b["block_id"] for b in (blocks or [])]
        root = {
            "block_id": document_id,
            "parent_id": "",
            "block_type": 1,
            "page": {"elements": [{"text_run": {"content": title}}]},
            "children": root_children,
        }
        seeded = [root]
        for b in blocks or []:
            blk = copy.deepcopy(b)
            blk.setdefault("parent_id", document_id)
            seeded.append(blk)
        self.blocks[document_id] = seeded

    def seed_wiki_node(self, node_token: str, obj_token: str, title: str = "Wiki Doc") -> None:
        self.wiki_nodes[node_token] = {
            "node_token": node_token,
            "obj_token": obj_token,
            "obj_type": "docx",
            "title": title,
        }

    def send_text_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        msg_id = self._next_id("om")
        self.sent_messages.append(
            {
                "message_id": msg_id,
                "chat_id": chat_id,
                "kind": "text",
                "text": text,
                "reply_to_message_id": reply_to_message_id,
                "reply_in_thread": reply_in_thread,
            }
        )
        return msg_id

    def send_card_message(
        self,
        chat_id: str,
        card: dict[str, Any],
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        msg_id = self._next_id("om_card")
        self.sent_messages.append(
            {
                "message_id": msg_id,
                "chat_id": chat_id,
                "kind": "interactive",
                "card": copy.deepcopy(card),
                "reply_to_message_id": reply_to_message_id,
                "reply_in_thread": reply_in_thread,
            }
        )
        return msg_id

    def update_card_message(self, message_id: str, card: dict[str, Any]) -> None:
        self.updated_cards.append({"message_id": message_id, "card": copy.deepcopy(card)})

    def delete_message(self, message_id: str) -> None:
        self.deleted_messages.append(message_id)

    def upload_im_image(
        self,
        image_bytes: bytes,
        *,
        image_type: Literal["message", "avatar"] = "message",
    ) -> str:
        image_key = self._next_id("img_v3")
        self.uploaded_media.append(
            {
                "kind": "im_image",
                "image_type": image_type,
                "image_key": image_key,
                "size": len(image_bytes),
                "bytes": image_bytes,
            }
        )
        return image_key

    def send_image_message(
        self,
        chat_id: str,
        image_key: str,
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        msg_id = self._next_id("om_img")
        self.sent_messages.append(
            {
                "message_id": msg_id,
                "chat_id": chat_id,
                "kind": "image",
                "image_key": image_key,
                "reply_to_message_id": reply_to_message_id,
                "reply_in_thread": reply_in_thread,
            }
        )
        return msg_id

    def download_message_resource(
        self,
        message_id: str,
        file_key: str,
        resource_type: Literal["image", "file"],
    ) -> bytes:
        key = (message_id, file_key, resource_type)
        if key not in self.resources:
            raise FeishuAPIError(f"Resource not found: {key}", code=404)
        return self.resources[key]

    def resolve_wiki_node(self, node_token: str) -> dict[str, Any]:
        if node_token not in self.wiki_nodes:
            raise FeishuAPIError(f"Wiki node not found: {node_token}", code=131005)
        return copy.deepcopy(self.wiki_nodes[node_token])

    def get_document_meta(self, document_id: str) -> dict[str, Any]:
        if document_id not in self.documents:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        return copy.deepcopy(self.documents[document_id])

    def get_document_raw_content(self, document_id: str) -> str:
        if document_id not in self.documents:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        lines: list[str] = []
        for blk in self.blocks.get(document_id, []):
            if blk.get("block_type") == 1:
                continue
            for field in (
                "text",
                "heading1",
                "heading2",
                "heading3",
                "heading4",
                "heading5",
                "heading6",
                "bullet",
                "ordered",
                "code",
                "quote",
                "todo",
            ):
                if field in blk:
                    elems = blk[field].get("elements", [])
                    lines.append(
                        "".join(e.get("text_run", {}).get("content", "") for e in elems)
                    )
                    break
        return "\n".join(lines)

    def list_document_blocks(self, document_id: str) -> list[dict[str, Any]]:
        if document_id not in self.blocks:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        return copy.deepcopy(self.blocks[document_id])

    def create_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        children: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]:
        if document_id not in self.blocks:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        parent = next(
            (b for b in self.blocks[document_id] if b["block_id"] == parent_block_id), None
        )
        if parent is None:
            raise FeishuAPIError(f"Parent block not found: {parent_block_id}", code=1770003)

        created: list[dict[str, Any]] = []
        parent_children: list[str] = list(parent.get("children", []))
        insert_at = len(parent_children) if index < 0 or index > len(parent_children) else index
        for offset, child in enumerate(children):
            blk = copy.deepcopy(child)
            blk_id = self._next_id("blk")
            blk["block_id"] = blk_id
            blk["parent_id"] = parent_block_id
            blk.setdefault("children", [])
            self.blocks[document_id].append(blk)
            parent_children.insert(insert_at + offset, blk_id)
            created.append(copy.deepcopy(blk))
        parent["children"] = parent_children
        self.documents[document_id]["revision_id"] += 1
        return created

    def create_block_descendant(
        self,
        document_id: str,
        parent_block_id: str,
        children_id: list[str],
        descendants: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]:
        if document_id not in self.blocks:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        parent = next(
            (b for b in self.blocks[document_id] if b["block_id"] == parent_block_id), None
        )
        if parent is None:
            raise FeishuAPIError(f"Parent block not found: {parent_block_id}", code=1770003)
        if not children_id or not descendants:
            return []
        if len(descendants) > 1000:
            raise FeishuAPIError(
                f"Too many descendants: {len(descendants)} > 1000", code=1770007
            )

        by_temp_id: dict[str, dict[str, Any]] = {}
        for raw_blk in descendants:
            temp_id = str(raw_blk.get("block_id") or "")
            if not temp_id or temp_id in by_temp_id:
                raise FeishuAPIError(f"Invalid or duplicate temporary block_id: {temp_id!r}", code=1770001)
            by_temp_id[temp_id] = raw_blk

        for root_temp_id in children_id:
            if root_temp_id not in by_temp_id:
                raise FeishuAPIError(f"children_id not found in descendants: {root_temp_id!r}", code=1770001)

        # Enforce real Feishu Docx v1 table & table_cell schema constraints
        for raw_blk in descendants:
            btype = raw_blk.get("block_type")
            raw_children = list(raw_blk.get("children") or [])
            for cid in raw_children:
                if cid not in by_temp_id:
                    raise FeishuAPIError(f"Descendant child not found: {cid!r}", code=1770006)
            if btype == 31:
                tbl = raw_blk.get("table") or {}
                prop = tbl.get("property") or {}
                if "merge_info" in prop:
                    raise FeishuAPIError("Read-only merge_info not allowed on table creation", code=1770001)
                row_size = prop.get("row_size")
                col_size = prop.get("column_size")
                if not isinstance(row_size, int) or row_size <= 0 or not isinstance(col_size, int) or col_size <= 0:
                    raise FeishuAPIError("Invalid table row_size/column_size", code=1770001)
                if len(raw_children) != row_size * col_size:
                    raise FeishuAPIError(
                        f"Table children ({len(raw_children)}) != row_size * column_size ({row_size * col_size})",
                        code=1770001,
                    )
                col_widths = prop.get("column_width")
                if col_widths is not None and (
                    not isinstance(col_widths, list)
                    or len(col_widths) != col_size
                    or any(not isinstance(w, int) or w < 50 for w in col_widths)
                ):
                    raise FeishuAPIError(
                        f"Invalid table column_width: {col_widths!r}", code=1770001
                    )
            elif btype == 32:
                if not isinstance(raw_blk.get("table_cell"), dict):
                    raise FeishuAPIError("table_cell block missing 'table_cell' dict", code=1770001)
                if not raw_children:
                    raise FeishuAPIError("table_cell must contain at least one child block", code=1770006)

        temp_to_real = {temp_id: self._next_id("blk") for temp_id in by_temp_id}
        parent_map: dict[str, str] = {root_tid: parent_block_id for root_tid in children_id}
        for temp_id, raw_blk in by_temp_id.items():
            for child_tid in raw_blk.get("children") or []:
                parent_map[child_tid] = temp_to_real[temp_id]

        mapped_by_real: dict[str, dict[str, Any]] = {}
        for raw_blk in descendants:
            temp_id = str(raw_blk["block_id"])
            real_id = temp_to_real[temp_id]
            blk = copy.deepcopy(raw_blk)
            blk["block_id"] = real_id
            blk["parent_id"] = parent_map.get(temp_id, parent_block_id)
            mapped_children = [temp_to_real[cid] for cid in (blk.get("children") or [])]
            blk["children"] = mapped_children
            if blk.get("block_type") == 31:
                blk.setdefault("table", {})["cells"] = list(mapped_children)
            self.blocks[document_id].append(blk)
            mapped_by_real[real_id] = blk

        parent_children: list[str] = list(parent.get("children", []))
        insert_at = len(parent_children) if index < 0 or index > len(parent_children) else index
        created_top: list[dict[str, Any]] = []
        for offset, root_tid in enumerate(children_id):
            real_id = temp_to_real[root_tid]
            parent_children.insert(insert_at + offset, real_id)
            created_top.append(copy.deepcopy(mapped_by_real[real_id]))
        parent["children"] = parent_children
        self.documents[document_id]["revision_id"] += 1
        return created_top

    def update_block_text(
        self,
        document_id: str,
        block_id: str,
        elements: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if document_id not in self.blocks:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        blk = next((b for b in self.blocks[document_id] if b["block_id"] == block_id), None)
        if blk is None:
            raise FeishuAPIError(f"Block not found: {block_id}", code=1770003)
        for field in (
            "text",
            "heading1",
            "heading2",
            "heading3",
            "heading4",
            "heading5",
            "heading6",
            "bullet",
            "ordered",
            "code",
            "quote",
            "todo",
        ):
            if field in blk:
                blk[field]["elements"] = copy.deepcopy(elements)
                break
        else:
            blk["text"] = {"elements": copy.deepcopy(elements)}
        self.documents[document_id]["revision_id"] += 1
        return copy.deepcopy(blk)

    def delete_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        start_index: int,
        end_index: int,
    ) -> None:
        if document_id not in self.blocks:
            raise FeishuAPIError(f"Document not found: {document_id}", code=1770002)
        parent = next(
            (b for b in self.blocks[document_id] if b["block_id"] == parent_block_id), None
        )
        if parent is None:
            raise FeishuAPIError(f"Parent block not found: {parent_block_id}", code=1770003)
        child_ids: list[str] = list(parent.get("children", []))
        removed = set(child_ids[start_index:end_index])
        del child_ids[start_index:end_index]
        parent["children"] = child_ids
        self.blocks[document_id] = [
            b for b in self.blocks[document_id] if b["block_id"] not in removed
        ]
        self.documents[document_id]["revision_id"] += 1

    def upload_media_for_docx_image(
        self,
        image_block_id: str,
        file_name: str,
        file_bytes: bytes,
    ) -> str:
        token = self._next_id("file_tok")
        self.uploaded_media.append(
            {
                "image_block_id": image_block_id,
                "file_name": file_name,
                "size": len(file_bytes),
                "file_token": token,
            }
        )
        return token

    def replace_image_block(
        self,
        document_id: str,
        image_block_id: str,
        file_token: str,
    ) -> dict[str, Any]:
        blk = next(
            (b for b in self.blocks.get(document_id, []) if b["block_id"] == image_block_id), None
        )
        if blk is None:
            raise FeishuAPIError(f"Image block not found: {image_block_id}", code=1770003)
        blk["image"] = {"token": file_token}
        self.documents[document_id]["revision_id"] += 1
        return copy.deepcopy(blk)

    def verify_credentials(self) -> dict[str, Any]:
        return {"ok": True, "mode": "fake"}

    def get_drive_root_meta(self) -> dict[str, Any]:
        return {
            "token": self.drive_root_token,
            "id": "root_id_1",
            "user_id": "ou_owner_1",
        }

    def list_drive_files(
        self,
        folder_token: str = "",
        *,
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        target_folder = folder_token or self.drive_root_token
        files = [
            copy.deepcopy(f)
            for f in self.drive_files.values()
            if f.get("parent_token") == target_folder
        ][:page_size]
        return {"files": files, "has_more": False, "next_page_token": ""}

    def search_drive_docs(
        self,
        query: str,
        *,
        doc_types: list[str] | None = None,
        count: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        q = query.lower()
        matches = []
        for f in self.drive_files.values():
            if doc_types and f.get("type") not in doc_types:
                continue
            if q in str(f.get("name", "")).lower():
                matches.append(
                    {
                        "docs_token": f["token"],
                        "docs_type": f["type"],
                        "title": f["name"],
                        "url": f.get("url", ""),
                    }
                )
        sliced = matches[offset : offset + count]
        return {"docs_entities": sliced, "has_more": False, "total": len(matches)}

    def create_drive_folder(self, name: str, folder_token: str) -> dict[str, Any]:
        tok = self._next_id("fldcn")
        url = f"https://example.feishu.cn/drive/folder/{tok}"
        self.drive_files[tok] = {
            "token": tok,
            "name": name,
            "type": "folder",
            "parent_token": folder_token,
            "url": url,
        }
        return {"token": tok, "url": url}

    def upload_file_to_drive(
        self,
        folder_token: str,
        file_name: str,
        file_bytes: bytes,
    ) -> dict[str, Any]:
        tok = self._next_id("boxcn")
        url = f"https://example.feishu.cn/file/{tok}"
        self.drive_files[tok] = {
            "token": tok,
            "name": file_name,
            "type": "file",
            "parent_token": folder_token,
            "url": url,
            "size": len(file_bytes),
        }
        self.uploaded_media.append(
            {
                "kind": "drive_file",
                "folder_token": folder_token,
                "file_name": file_name,
                "file_token": tok,
                "size": len(file_bytes),
                "bytes": file_bytes,
            }
        )
        return {"file_token": tok, "url": url, "version": "1"}

    def move_drive_file(
        self,
        file_token: str,
        file_type: str,
        target_folder_token: str,
    ) -> dict[str, Any]:
        if file_token not in self.drive_files:
            raise FeishuAPIError(f"Drive file not found: {file_token}", code=1061007)
        self.drive_files[file_token]["parent_token"] = target_folder_token
        return {"task_id": self._next_id("task")}

    def delete_drive_file(self, file_token: str, file_type: str) -> dict[str, Any]:
        if file_token not in self.drive_files:
            raise FeishuAPIError(f"Drive file not found: {file_token}", code=1061007)
        del self.drive_files[file_token]
        return {"task_id": self._next_id("task")}

    def create_docx(self, title: str, folder_token: str = "") -> dict[str, Any]:
        doc_id = self._next_id("doxcn")
        self.seed_document(doc_id, title=title, blocks=[])
        self.drive_files[doc_id] = {
            "token": doc_id,
            "name": title,
            "type": "docx",
            "parent_token": folder_token or self.drive_root_token,
            "url": f"https://example.feishu.cn/docx/{doc_id}",
        }
        return {"document_id": doc_id, "title": title, "revision_id": 1}

    def list_wiki_spaces(
        self,
        *,
        page_size: int = 20,
        page_token: str = "",
    ) -> dict[str, Any]:
        return {"items": copy.deepcopy(self.wiki_spaces[:page_size]), "has_more": False, "page_token": ""}

    def list_wiki_nodes(
        self,
        space_id: str,
        *,
        parent_node_token: str = "",
        page_size: int = 50,
        page_token: str = "",
    ) -> dict[str, Any]:
        nodes = [
            copy.deepcopy(n)
            for n in self.wiki_space_nodes.get(space_id, [])
            if n.get("parent_node_token", "") == parent_node_token
        ][:page_size]
        return {"items": nodes, "has_more": False, "page_token": ""}

    # ------------------------------------------------------------------
    # Drive Import & Feishu Spreadsheets (Sheets v2 + v3)
    # ------------------------------------------------------------------
    def seed_spreadsheet(
        self,
        spreadsheet_token: str,
        *,
        title: str = "Test Sheet",
        tabs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.spreadsheets[spreadsheet_token] = {
            "spreadsheet_token": spreadsheet_token,
            "title": title,
            "owner_id": "ou_owner_1",
            "url": f"https://my.feishu.cn/sheets/{spreadsheet_token}",
        }
        if tabs is None:
            tabs = [
                {
                    "sheet_id": "sht001",
                    "title": "Sheet1",
                    "index": 0,
                    "hidden": False,
                    "resource_type": "sheet",
                    "grid_properties": {
                        "row_count": 200,
                        "column_count": 20,
                        "frozen_row_count": 0,
                        "frozen_column_count": 0,
                    },
                }
            ]
        self.sheet_tabs[spreadsheet_token] = copy.deepcopy(tabs)

    def upload_import_media(
        self,
        file_name: str,
        file_bytes: bytes,
        *,
        obj_type: str = "sheet",
        file_extension: str = "xlsx",
    ) -> str:
        tok = self._next_id("boxcnImp")
        self.uploaded_media.append(
            {
                "kind": "import_media",
                "file_name": file_name,
                "file_token": tok,
                "obj_type": obj_type,
                "file_extension": file_extension,
                "size": len(file_bytes),
                "bytes": file_bytes,
            }
        )
        return tok

    def create_import_task(
        self,
        *,
        file_token: str,
        file_extension: str,
        target_type: str = "sheet",
        file_name: str,
        mount_folder_token: str = "",
    ) -> dict[str, Any]:
        ticket = self._next_id("ticket")
        sheet_tok = self._next_id("shtcn")
        self.seed_spreadsheet(sheet_tok, title=file_name)
        self.drive_files[sheet_tok] = {
            "token": sheet_tok,
            "name": file_name,
            "type": target_type,
            "parent_token": mount_folder_token or self.drive_root_token,
            "url": f"https://my.feishu.cn/sheets/{sheet_tok}",
        }
        self.import_tasks[ticket] = {
            "ticket": ticket,
            "type": target_type,
            "file_token": file_token,
            "file_extension": file_extension,
            "file_name": file_name,
            "mount_folder_token": mount_folder_token,
            "token": sheet_tok,
            "url": f"https://my.feishu.cn/sheets/{sheet_tok}",
            "job_status": 0,
            "job_error_msg": "success",
        }
        self.import_poll_counts[ticket] = 0
        return {"ticket": ticket}

    def get_import_task(self, ticket: str) -> dict[str, Any]:
        if ticket not in self.import_tasks:
            raise FeishuAPIError(f"Import task not found: {ticket}", code=1069901)
        self.import_poll_counts[ticket] = self.import_poll_counts.get(ticket, 0) + 1
        task = copy.deepcopy(self.import_tasks[ticket])
        if task.get("job_status") == 0 and self.import_poll_counts[ticket] < self.import_polls_before_done:
            task["job_status"] = 2
            task["job_error_msg"] = "processing"
        return task

    def create_spreadsheet(self, title: str, folder_token: str = "") -> dict[str, Any]:
        tok = self._next_id("shtcn")
        self.seed_spreadsheet(tok, title=title)
        url = f"https://my.feishu.cn/sheets/{tok}"
        self.drive_files[tok] = {
            "token": tok,
            "name": title,
            "type": "sheet",
            "parent_token": folder_token or self.drive_root_token,
            "url": url,
        }
        return {
            "spreadsheet_token": tok,
            "title": title,
            "folder_token": folder_token or self.drive_root_token,
            "url": url,
        }

    def get_spreadsheet(self, spreadsheet_token: str) -> dict[str, Any]:
        if spreadsheet_token not in self.spreadsheets:
            raise FeishuAPIError(f"Spreadsheet not found: {spreadsheet_token}", code=1310213)
        return copy.deepcopy(self.spreadsheets[spreadsheet_token])

    def update_spreadsheet_title(self, spreadsheet_token: str, title: str) -> dict[str, Any]:
        if spreadsheet_token not in self.spreadsheets:
            raise FeishuAPIError(f"Spreadsheet not found: {spreadsheet_token}", code=1310213)
        self.spreadsheets[spreadsheet_token]["title"] = title
        return {"title": title}

    def query_sheets(self, spreadsheet_token: str) -> list[dict[str, Any]]:
        if spreadsheet_token not in self.sheet_tabs:
            raise FeishuAPIError(f"Spreadsheet not found: {spreadsheet_token}", code=1310213)
        return copy.deepcopy(self.sheet_tabs[spreadsheet_token])

    def read_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        *,
        value_render_option: str = "ToString",
        date_time_render_option: str = "FormattedString",
    ) -> dict[str, Any]:
        sheet_id = range_str.split("!", 1)[0]
        vals = copy.deepcopy(self.sheet_values.get((spreadsheet_token, sheet_id), []))
        return {
            "revision": 1,
            "spreadsheetToken": spreadsheet_token,
            "valueRange": {"range": range_str, "values": vals},
        }

    def batch_read_sheet_values(
        self,
        spreadsheet_token: str,
        ranges: list[str],
        *,
        value_render_option: str = "ToString",
        date_time_render_option: str = "FormattedString",
    ) -> dict[str, Any]:
        vrs = []
        for r in ranges:
            sheet_id = r.split("!", 1)[0]
            vrs.append(
                {
                    "range": r,
                    "values": copy.deepcopy(self.sheet_values.get((spreadsheet_token, sheet_id), [])),
                }
            )
        return {"revision": 1, "spreadsheetToken": spreadsheet_token, "valueRanges": vrs}

    def write_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
    ) -> dict[str, Any]:
        sheet_id = range_str.split("!", 1)[0]
        self.sheet_values[(spreadsheet_token, sheet_id)] = copy.deepcopy(values)
        cols = max((len(r) for r in values), default=0)
        return {
            "spreadsheetToken": spreadsheet_token,
            "updatedRange": range_str,
            "updatedRows": len(values),
            "updatedColumns": cols,
            "updatedCells": len(values) * cols,
            "revision": 2,
        }

    def batch_write_sheet_values(
        self,
        spreadsheet_token: str,
        value_ranges: list[dict[str, Any]],
    ) -> dict[str, Any]:
        responses = []
        for vr in value_ranges:
            responses.append(
                self.write_sheet_values(spreadsheet_token, vr["range"], vr["values"])
            )
        return {"responses": responses, "revision": 3}

    def append_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
        *,
        insert_data_option: str = "INSERT_ROWS",
    ) -> dict[str, Any]:
        sheet_id = range_str.split("!", 1)[0]
        cur = self.sheet_values.setdefault((spreadsheet_token, sheet_id), [])
        cur.extend(copy.deepcopy(values))
        return {
            "spreadsheetToken": spreadsheet_token,
            "tableRange": range_str,
            "updates": {"updatedRows": len(values), "insertDataOption": insert_data_option},
        }

    def prepend_sheet_values(
        self,
        spreadsheet_token: str,
        range_str: str,
        values: list[list[Any]],
    ) -> dict[str, Any]:
        sheet_id = range_str.split("!", 1)[0]
        cur = self.sheet_values.setdefault((spreadsheet_token, sheet_id), [])
        self.sheet_values[(spreadsheet_token, sheet_id)] = copy.deepcopy(values) + cur
        return {"spreadsheetToken": spreadsheet_token, "updatedRange": range_str, "updatedRows": len(values)}

    def style_sheet_cells(
        self,
        spreadsheet_token: str,
        range_str: str,
        style: dict[str, Any],
    ) -> dict[str, Any]:
        rec = {"spreadsheet_token": spreadsheet_token, "range": range_str, "style": copy.deepcopy(style)}
        self.sheet_styles.append(rec)
        return {"updates": {"updatedRange": range_str}}

    def batch_style_sheet_cells(
        self,
        spreadsheet_token: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        self.sheet_styles.append({"spreadsheet_token": spreadsheet_token, "batch": copy.deepcopy(items)})
        return {"totalUpdatedCells": len(items)}

    def merge_sheet_cells(
        self,
        spreadsheet_token: str,
        range_str: str,
        *,
        merge_type: str = "MERGE_ALL",
    ) -> dict[str, Any]:
        rec = {"action": "merge", "spreadsheet_token": spreadsheet_token, "range": range_str, "mergeType": merge_type}
        self.sheet_merges.append(rec)
        return rec

    def unmerge_sheet_cells(self, spreadsheet_token: str, range_str: str) -> dict[str, Any]:
        rec = {"action": "unmerge", "spreadsheet_token": spreadsheet_token, "range": range_str}
        self.sheet_merges.append(rec)
        return rec

    def batch_update_sheets(
        self,
        spreadsheet_token: str,
        requests: list[dict[str, Any]],
    ) -> dict[str, Any]:
        tabs = self.sheet_tabs.setdefault(spreadsheet_token, [])
        replies: list[dict[str, Any]] = []
        for req in requests:
            if "addSheet" in req:
                props = req["addSheet"].get("properties", {})
                sid = self._next_id("sht")
                tab = {
                    "sheet_id": sid,
                    "title": props.get("title", "NewSheet"),
                    "index": props.get("index", len(tabs)),
                    "hidden": False,
                    "resource_type": "sheet",
                    "grid_properties": {"row_count": 200, "column_count": 20, "frozen_row_count": 0, "frozen_column_count": 0},
                }
                tabs.append(tab)
                replies.append({"addSheet": {"properties": {"sheetId": sid, "title": tab["title"], "index": tab["index"]}}})
            elif "copySheet" in req:
                src_id = req["copySheet"]["source"]["sheetId"]
                dest_title = req["copySheet"].get("destination", {}).get("title") or f"{src_id}_copy"
                sid = self._next_id("sht")
                tab = {
                    "sheet_id": sid,
                    "title": dest_title,
                    "index": len(tabs),
                    "hidden": False,
                    "resource_type": "sheet",
                    "grid_properties": {"row_count": 200, "column_count": 20, "frozen_row_count": 0, "frozen_column_count": 0},
                }
                tabs.append(tab)
                replies.append({"copySheet": {"properties": {"sheetId": sid, "title": dest_title}}})
            elif "updateSheet" in req:
                props = req["updateSheet"]["properties"]
                sid = props["sheetId"]
                tab = next((t for t in tabs if t["sheet_id"] == sid), None)
                if tab is None:
                    raise FeishuAPIError(f"Sheet not found: {sid}", code=1310214)
                if "title" in props:
                    tab["title"] = props["title"]
                if "index" in props:
                    tab["index"] = props["index"]
                if "hidden" in props:
                    tab["hidden"] = props["hidden"]
                if "frozenRowCount" in props:
                    tab["grid_properties"]["frozen_row_count"] = props["frozenRowCount"]
                if "frozenColCount" in props:
                    tab["grid_properties"]["frozen_column_count"] = props["frozenColCount"]
                replies.append({"updateSheet": {"properties": copy.deepcopy(props)}})
            elif "deleteSheet" in req:
                sid = req["deleteSheet"]["sheetId"]
                before = len(tabs)
                self.sheet_tabs[spreadsheet_token] = [t for t in tabs if t["sheet_id"] != sid]
                if len(self.sheet_tabs[spreadsheet_token]) == before:
                    raise FeishuAPIError(f"Sheet not found: {sid}", code=1310214)
                replies.append({"deleteSheet": {"result": True, "sheetId": sid}})
        return {"replies": replies}

    def insert_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        inherit_style: str = "",
    ) -> dict[str, Any]:
        rec = {
            "op": "insert",
            "spreadsheet_token": spreadsheet_token,
            "sheet_id": sheet_id,
            "major_dimension": major_dimension,
            "start_index": start_index,
            "end_index": end_index,
            "inherit_style": inherit_style,
        }
        self.sheet_dim_ops.append(rec)
        return rec

    def add_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        length: int,
    ) -> dict[str, Any]:
        rec = {
            "op": "add",
            "spreadsheet_token": spreadsheet_token,
            "sheet_id": sheet_id,
            "major_dimension": major_dimension,
            "length": length,
        }
        self.sheet_dim_ops.append(rec)
        return rec

    def update_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        fixed_size: int | None = None,
        visible: bool | None = None,
    ) -> dict[str, Any]:
        rec = {
            "op": "update",
            "spreadsheet_token": spreadsheet_token,
            "sheet_id": sheet_id,
            "major_dimension": major_dimension,
            "start_index": start_index,
            "end_index": end_index,
            "fixed_size": fixed_size,
            "visible": visible,
        }
        self.sheet_dim_ops.append(rec)
        return rec

    def delete_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
    ) -> dict[str, Any]:
        rec = {
            "op": "delete",
            "spreadsheet_token": spreadsheet_token,
            "sheet_id": sheet_id,
            "major_dimension": major_dimension,
            "start_index": start_index,
            "end_index": end_index,
        }
        self.sheet_dim_ops.append(rec)
        return rec

    def move_sheet_dimension(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        major_dimension: str,
        start_index: int,
        end_index: int,
        destination_index: int,
    ) -> dict[str, Any]:
        rec = {
            "op": "move",
            "spreadsheet_token": spreadsheet_token,
            "sheet_id": sheet_id,
            "major_dimension": major_dimension,
            "start_index": start_index,
            "end_index": end_index,
            "destination_index": destination_index,
        }
        self.sheet_dim_ops.append(rec)
        return rec

    def find_in_sheet(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        find_text: str,
        range_str: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        rows = self.sheet_values.get((spreadsheet_token, sheet_id), [])
        matched: list[str] = []
        matched_rows: set[int] = set()
        for r_idx, row in enumerate(rows, start=1):
            for c_idx, val in enumerate(row, start=1):
                text = "" if val is None else str(val)
                hay = text if match_case else text.lower()
                ndl = find_text if match_case else find_text.lower()
                hit = (hay == ndl) if match_entire_cell else (ndl in hay)
                if hit:
                    col = chr(ord("A") + c_idx - 1)
                    matched.append(f"{col}{r_idx}")
                    matched_rows.add(r_idx)
        return {
            "find_result": {
                "matched_cells": matched,
                "matched_formula_cells": [],
                "rows_count": len(matched_rows),
            }
        }

    def replace_in_sheet(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        find_text: str,
        replacement: str,
        range_str: str = "",
        match_case: bool = False,
        match_entire_cell: bool = False,
        search_by_regex: bool = False,
        include_formulas: bool = False,
    ) -> dict[str, Any]:
        rows = self.sheet_values.get((spreadsheet_token, sheet_id), [])
        matched: list[str] = []
        matched_rows: set[int] = set()
        for r_idx, row in enumerate(rows, start=1):
            for c_idx, val in enumerate(row, start=1):
                text = "" if val is None else str(val)
                if find_text in text:
                    row[c_idx - 1] = text.replace(find_text, replacement)
                    col = chr(ord("A") + c_idx - 1)
                    matched.append(f"{col}{r_idx}")
                    matched_rows.add(r_idx)
        return {
            "replace_result": {
                "matched_cells": matched,
                "matched_formula_cells": [],
                "rows_count": len(matched_rows),
            }
        }

    def get_sheet_filter(self, spreadsheet_token: str, sheet_id: str) -> dict[str, Any]:
        return {"sheet_filter_info": copy.deepcopy(self.sheet_filters.get((spreadsheet_token, sheet_id), {}))}

    def create_sheet_filter(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        range_str: str,
        col: str = "",
        condition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        info = {"range": range_str, "filtered_out_rows": [], "filter_infos": []}
        if col and condition:
            info["filter_infos"].append({"col": col, "conditions": [condition]})
        self.sheet_filters[(spreadsheet_token, sheet_id)] = info
        return {"sheet_filter_info": copy.deepcopy(info)}

    def update_sheet_filter(
        self,
        spreadsheet_token: str,
        sheet_id: str,
        *,
        col: str,
        condition: dict[str, Any],
    ) -> dict[str, Any]:
        info = self.sheet_filters.setdefault((spreadsheet_token, sheet_id), {"range": sheet_id, "filter_infos": []})
        info["filter_infos"] = [{"col": col, "conditions": [condition]}]
        return {"sheet_filter_info": copy.deepcopy(info)}

    def delete_sheet_filter(self, spreadsheet_token: str, sheet_id: str) -> dict[str, Any]:
        self.sheet_filters.pop((spreadsheet_token, sheet_id), None)
        return {"deleted": True}


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace_demo"
    ws.mkdir()
    (ws / "README.md").write_text("# Demo Workspace\n", encoding="utf-8")
    return ws


@pytest.fixture
def test_settings(tmp_path: Path, tmp_workspace: Path) -> Settings:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("# test config\n", encoding="utf-8")
    return Settings(
        base_dir=tmp_path,
        config_path=cfg_path,
        app=AppConfig(
            db_path=str(tmp_path / "data" / "test.db"),
            media_dir=str(tmp_path / "data" / "media"),
            log_level="DEBUG",
            max_concurrency=2,
        ),
        feishu=FeishuConfig(
            domain="feishu",
            allowed_open_ids=["ou_owner_1"],
            allow_group_at=True,
            card_update_interval_seconds=0.2,
            approval_ttl_minutes=30,
        ),
        workspaces=WorkspacesConfig(
            default="demo",
            items={
                "demo": WorkspaceEntry(path=str(tmp_workspace), description="Demo workspace"),
            },
        ),
        docs=DocsConfig(
            default="diary",
            restrict_writes_to_configured=False,
            items={
                "diary": DocEntry(
                    target="https://example.feishu.cn/docx/doxcnDiary123",
                    description="Personal diary",
                ),
                "weekly": DocEntry(
                    target="https://example.feishu.cn/wiki/wikcnWeekly456",
                    description="Weekly wiki",
                ),
            },
        ),
        agy=AgyConfig(
            binary="agy",
            mode="auto",
            sandbox=True,
            dangerously_skip_permissions=False,
            allow_all_local_files=False,
            use_acp_for_turns=False,
            timeout_seconds=60,
            mcp_server_name="feishu-docs",
        ),
        secrets=SecretsConfig(
            app_id="cli_test_app_id",
            app_secret="sec_test_app_secret",
        ),
    )


@pytest.fixture
def state_store(test_settings: Settings) -> StateStore:
    store = StateStore(test_settings.resolved_db_path)
    yield store
    store.close()


@pytest.fixture
def fake_feishu_client() -> FakeFeishuClient:
    client = FakeFeishuClient()
    client.seed_document(
        "doxcnDiary123",
        title="2026 日记",
        blocks=[
            {
                "block_id": "blk_h1",
                "block_type": 3,
                "heading1": {"elements": [{"text_run": {"content": "12月17日"}}]},
            },
            {
                "block_id": "blk_p1",
                "block_type": 2,
                "text": {"elements": [{"text_run": {"content": "今天开始搭建飞书 Agent。"}}]},
            },
        ],
    )
    client.seed_document(
        "doxcnWeekly789",
        title="周报汇总",
        blocks=[
            {
                "block_id": "blk_w1",
                "block_type": 2,
                "text": {"elements": [{"text_run": {"content": "本周计划。"}}]},
            }
        ],
    )
    client.seed_wiki_node("wikcnWeekly456", "doxcnWeekly789", title="周报汇总")
    return client


@pytest.fixture(autouse=True)
def _isolate_host_tmux_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from discovering or sending keys to real host tmux panes."""
    from feishu_agent.agy.conversations import LocalConversationsService

    monkeypatch.setattr(LocalConversationsService, "_discover_tmux_panes", lambda self: [])
