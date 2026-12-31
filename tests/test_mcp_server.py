"""Tests for the scoped local Feishu Docs MCP server (`feishu_agent.mcp_server`)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from feishu_agent.config import Settings, WorkspaceEntry, WorkspacesConfig
from feishu_agent.exceptions import AuthorizationError, DocumentAccessError
from feishu_agent.mcp_server import create_mcp_server
from feishu_agent.mcp_server.server import configure_stderr_logging
from feishu_agent.models import DocBlockSummary, DocContent, DocRef, PendingApproval
from feishu_agent.protocols import DocsServiceProtocol
from feishu_agent.storage.store import StateStore, iso_utc, utc_now


class FakeDocsService:
    """In-memory DocsServiceProtocol implementation for deterministic MCP server tests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mutations: list[dict[str, Any]] = []
        self.prepare_calls: list[dict[str, Any]] = []
        self.docs: dict[str, dict[str, Any]] = {
            "doxcnDiary123": {
                "title": "2026 日记",
                "revision_id": 3,
                "blocks": [
                    DocBlockSummary(
                        block_id="blk_h1",
                        parent_id="doxcnDiary123",
                        block_type=3,
                        block_type_name="heading1",
                        text="12月17日",
                        level=1,
                    ),
                    DocBlockSummary(
                        block_id="blk_p1",
                        parent_id="doxcnDiary123",
                        block_type=2,
                        block_type_name="text",
                        text="今天开始搭建飞书 Agent。",
                        level=0,
                    ),
                    DocBlockSummary(
                        block_id="blk_p2",
                        parent_id="doxcnDiary123",
                        block_type=2,
                        block_type_name="text",
                        text="待补充实验记录。",
                        level=0,
                    ),
                ],
            },
            "doxcnWeekly789": {
                "title": "周报汇总",
                "revision_id": 1,
                "blocks": [
                    DocBlockSummary(
                        block_id="blk_w1",
                        parent_id="doxcnWeekly789",
                        block_type=2,
                        block_type_name="text",
                        text="本周计划。",
                        level=0,
                    )
                ],
            },
        }

    def list_configured_docs(self) -> list[dict[str, str]]:
        return [
            {
                "alias": alias,
                "target": entry.target,
                "description": entry.description,
            }
            for alias, entry in self.settings.docs.items.items()
        ]

    def resolve_doc(self, target_or_alias: str) -> DocRef:
        if target_or_alias == "diary" or "doxcnDiary123" in target_or_alias:
            return DocRef(
                alias="diary" if target_or_alias == "diary" else None,
                raw_target=target_or_alias,
                target_type="docx",
                token="doxcnDiary123",
                document_id="doxcnDiary123",
                title="2026 日记",
                url="https://example.feishu.cn/docx/doxcnDiary123",
            )
        if target_or_alias == "weekly" or "wikcnWeekly456" in target_or_alias:
            return DocRef(
                alias="weekly" if target_or_alias == "weekly" else None,
                raw_target=target_or_alias,
                target_type="wiki",
                token="wikcnWeekly456",
                document_id="doxcnWeekly789",
                title="周报汇总",
                url="https://example.feishu.cn/wiki/wikcnWeekly456",
            )
        raise DocumentAccessError(f"Unknown document target: {target_or_alias}")

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent:
        ref = self.resolve_doc(target_or_alias)
        assert ref.document_id is not None
        doc = self.docs[ref.document_id]
        lines = [
            f"# {b.text}" if b.block_type == 3 else b.text
            for b in doc["blocks"]
        ]
        markdown = "\n\n".join(lines)[:max_chars]
        raw_text = "\n".join(b.text for b in doc["blocks"])[:max_chars]
        return DocContent(
            document_id=ref.document_id,
            title=doc["title"],
            revision_id=doc["revision_id"],
            markdown=markdown,
            raw_text=raw_text,
            blocks=list(doc["blocks"]),
        )

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        assert ref.document_id is not None
        doc = self.docs[ref.document_id]
        headings = [
            {"block_id": b.block_id, "level": b.level, "text": b.text}
            for b in doc["blocks"]
            if b.block_type_name.startswith("heading")
        ]
        blocks = [
            {
                "block_id": b.block_id,
                "block_type_name": b.block_type_name,
                "text": b.text,
            }
            for b in doc["blocks"]
        ]
        return {
            "document_id": ref.document_id,
            "title": doc["title"],
            "headings": headings,
            "blocks": blocks,
        }

    def append_markdown(
        self,
        target_or_alias: str,
        markdown: str,
        *,
        parent_block_id: str | None = None,
        after_block_id: str | None = None,
    ) -> dict[str, Any]:
        if (
            self.settings.docs.restrict_writes_to_configured
            and target_or_alias not in self.settings.docs.items
        ):
            raise AuthorizationError(f"Write target '{target_or_alias}' is not configured.")
        ref = self.resolve_doc(target_or_alias)
        assert ref.document_id is not None
        new_id = f"blk_new_{len(self.mutations) + 1}"
        self.docs[ref.document_id]["blocks"].append(
            DocBlockSummary(
                block_id=new_id,
                parent_id=parent_block_id or ref.document_id,
                block_type=2,
                block_type_name="text",
                text=markdown,
            )
        )
        self.docs[ref.document_id]["revision_id"] += 1
        rec = {
            "op": "append_markdown",
            "document_id": ref.document_id,
            "markdown": markdown,
            "parent_block_id": parent_block_id,
            "after_block_id": after_block_id,
            "created_block_ids": [new_id],
        }
        self.mutations.append(rec)
        return {
            "ok": True,
            "document_id": ref.document_id,
            "created_count": 1,
            "created_block_ids": [new_id],
            "parent_block_id": parent_block_id or ref.document_id,
            "after_block_id": after_block_id,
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
        assert ref.document_id is not None
        img_block_id = f"blk_img_{len(self.mutations) + 1}"
        rec = {
            "op": "upload_image_to_doc",
            "document_id": ref.document_id,
            "local_image_path": local_image_path,
            "caption": caption,
            "parent_block_id": parent_block_id,
            "image_block_id": img_block_id,
        }
        self.mutations.append(rec)
        return {
            "ok": True,
            "document_id": ref.document_id,
            "image_block_id": img_block_id,
            "file_token": "file_tok_123",
            "caption": caption,
        }

    def upload_file_to_drive(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        file_name: str = "",
    ) -> dict[str, Any]:
        file_token = f"boxcn_{len(self.mutations) + 1}"
        resolved_name = file_name or Path(local_file_path).name
        rec = {
            "op": "upload_file_to_drive",
            "local_file_path": local_file_path,
            "folder_token": folder_token or "fldcnRoot001",
            "file_name": resolved_name,
            "file_token": file_token,
        }
        self.mutations.append(rec)
        return {
            "status": "ok",
            "file_token": file_token,
            "file_name": resolved_name,
            "folder_token": folder_token or "fldcnRoot001",
            "size_bytes": Path(local_file_path).stat().st_size,
            "url": f"https://example.feishu.cn/file/{file_token}",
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
        msg_id = f"om_img_{len(self.mutations) + 1}"
        image_key = f"img_v3_{len(self.mutations) + 1}"
        rec = {
            "op": "send_image_to_chat",
            "chat_id": chat_id,
            "local_image_path": local_image_path,
            "caption": caption,
            "reply_to_message_id": reply_to_message_id,
            "reply_in_thread": reply_in_thread,
            "image_key": image_key,
            "message_id": msg_id,
        }
        self.mutations.append(rec)
        return {
            "status": "ok",
            "chat_id": chat_id,
            "image_key": image_key,
            "message_id": msg_id,
            "caption_message_id": f"om_cap_{len(self.mutations)}" if caption else None,
            "file_name": Path(local_image_path).name,
            "size_bytes": Path(local_image_path).stat().st_size,
            "reply_in_thread": reply_in_thread,
        }

    def prepare_replace_block(
        self,
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        assert ref.document_id is not None
        doc = self.docs[ref.document_id]
        block = next((b for b in doc["blocks"] if b.block_id == block_id), None)
        if block is None:
            raise DocumentAccessError(f"Block '{block_id}' not found in {ref.document_id}")
        self.prepare_calls.append(
            {
                "op": "prepare_replace_block",
                "document_id": ref.document_id,
                "block_id": block_id,
                "new_markdown": new_markdown,
            }
        )
        return {
            "document_id": ref.document_id,
            "doc_label": f"{doc['title']} ({ref.alias or ref.document_id})",
            "summary": f"Replace block {block_id}",
            "preview_before": block.text,
            "preview_after": new_markdown,
            "payload": {
                "document_id": ref.document_id,
                "block_id": block_id,
                "new_markdown": new_markdown,
            },
        }

    def prepare_delete_blocks(
        self,
        target_or_alias: str,
        block_ids: list[str],
    ) -> dict[str, Any]:
        ref = self.resolve_doc(target_or_alias)
        assert ref.document_id is not None
        doc = self.docs[ref.document_id]
        found: list[DocBlockSummary] = []
        for bid in block_ids:
            block = next((b for b in doc["blocks"] if b.block_id == bid), None)
            if block is None:
                raise DocumentAccessError(f"Block '{bid}' not found in {ref.document_id}")
            found.append(block)
        self.prepare_calls.append(
            {
                "op": "prepare_delete_blocks",
                "document_id": ref.document_id,
                "block_ids": list(block_ids),
            }
        )
        return {
            "document_id": ref.document_id,
            "doc_label": f"{doc['title']} ({ref.alias or ref.document_id})",
            "summary": f"Delete {len(found)} block(s): {', '.join(block_ids)}",
            "preview_before": "\n".join(f"- [{b.block_id}] {b.text}" for b in found),
            "preview_after": "(deleted)",
            "payload": {
                "document_id": ref.document_id,
                "block_ids": list(block_ids),
            },
        }

    def execute_approved_action(self, approval: PendingApproval) -> dict[str, Any]:
        return {"ok": True, "approval_id": approval.approval_id}


def _extract_json(call_result: Any) -> dict[str, Any]:
    """Extract JSON dict payload from an MCP CallToolResult."""
    assert not call_result.is_error, f"Unexpected tool error: {call_result.content}"
    if call_result.structured_content is not None:
        return dict(call_result.structured_content)
    assert call_result.content, "Empty tool content"
    return json.loads(call_result.content[0].text)


@pytest.fixture
def fake_docs_service(test_settings: Settings) -> FakeDocsService:
    svc = FakeDocsService(test_settings)
    assert isinstance(svc, DocsServiceProtocol)
    return svc


@pytest.fixture
def mcp_server(
    test_settings: Settings,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
):
    return create_mcp_server(
        test_settings,
        docs_service=fake_docs_service,
        store=state_store,
    )


async def test_list_tools_and_schemas(mcp_server) -> None:
    expected_tools = {
        "list_docs",
        "resolve_doc",
        "read_doc",
        "get_doc_outline",
        "append_markdown",
        "upload_image_to_doc",
        "send_image_to_chat",
        "schedule_feishu_alarm",
        "list_feishu_alarms",
        "cancel_feishu_alarm",
        "start_feishu_swarm",
        "start_feishu_goal",
        "propose_replace_block",
        "propose_delete_blocks",
        "check_approval_status",
        "list_local_conversations",
        "read_local_conversation",
        "send_to_local_conversation",
        "get_drive_root",
        "list_drive_files",
        "search_drive_docs",
        "list_wiki_spaces",
        "list_wiki_nodes",
        "create_drive_folder",
        "upload_file_to_drive",
        "create_docx",
        "propose_move_drive_file",
        "propose_delete_drive_file",
        "import_file_to_sheet",
        "create_spreadsheet",
        "get_spreadsheet_info",
        "update_spreadsheet_title",
        "read_sheet",
        "write_sheet",
        "append_sheet_rows",
        "style_sheet",
        "manage_sheet_tabs",
        "manage_sheet_dimensions",
        "manage_sheet_filter",
        "find_in_sheet",
        "replace_in_sheet",
        "propose_delete_sheet_tab",
        "propose_delete_sheet_dimension",
        "list_managed_groups",
        "get_group_policy",
        "update_group_policy",
        "update_group_member_role",
    }

    async with Client(mcp_server) as client:
        listed = await client.list_tools()

    tools_by_name = {t.name: t for t in listed.tools}
    assert set(tools_by_name) == expected_tools

    # Verify key input schemas & required parameters
    replace_schema = tools_by_name["propose_replace_block"].input_schema
    assert {"target_or_alias", "block_id", "new_markdown", "turn_token"} <= set(
        replace_schema.get("required", [])
    )

    delete_schema = tools_by_name["propose_delete_blocks"].input_schema
    assert {"target_or_alias", "block_ids", "turn_token"} <= set(
        delete_schema.get("required", [])
    )
    assert delete_schema["properties"]["block_ids"]["type"] == "array"

    append_schema = tools_by_name["append_markdown"].input_schema
    assert set(append_schema.get("required", [])) == {"target_or_alias", "markdown"}
    assert "turn_token" in append_schema["properties"]
    assert "after_block_id" in append_schema["properties"]

    read_schema = tools_by_name["read_doc"].input_schema
    assert read_schema["properties"]["max_chars"]["type"] == "integer"

    # Verify read-only annotations
    for ro_name in ("list_docs", "resolve_doc", "read_doc", "get_doc_outline", "check_approval_status"):
        ann = tools_by_name[ro_name].annotations
        assert ann is not None and ann.read_only_hint is True
    for rw_name in ("append_markdown", "upload_image_to_doc", "propose_replace_block", "propose_delete_blocks"):
        ann = tools_by_name[rw_name].annotations
        assert ann is not None and ann.read_only_hint is False


async def test_read_only_tools(mcp_server) -> None:
    async with Client(mcp_server) as client:
        # 1. list_docs
        docs_data = _extract_json(await client.call_tool("list_docs", {}))
        assert docs_data["default_alias"] == "diary"
        aliases = {d["alias"] for d in docs_data["docs"]}
        assert aliases == {"diary", "weekly"}

        # 2. resolve_doc (alias & wiki URL)
        diary_ref = _extract_json(await client.call_tool("resolve_doc", {"target_or_alias": "diary"}))
        assert diary_ref["document_id"] == "doxcnDiary123"
        assert diary_ref["target_type"] == "docx"

        wiki_ref = _extract_json(
            await client.call_tool(
                "resolve_doc",
                {"target_or_alias": "https://example.feishu.cn/wiki/wikcnWeekly456"},
            )
        )
        assert wiki_ref["document_id"] == "doxcnWeekly789"
        assert wiki_ref["target_type"] == "wiki"

        # Unknown doc surfaces clean ToolError message
        bad_ref = await client.call_tool("resolve_doc", {"target_or_alias": "nonexistent"})
        assert bad_ref.is_error is True
        assert "Unknown document target" in bad_ref.content[0].text

        # 3. read_doc
        doc_content = _extract_json(
            await client.call_tool("read_doc", {"target_or_alias": "diary", "max_chars": 500})
        )
        assert doc_content["document_id"] == "doxcnDiary123"
        assert doc_content["title"] == "2026 日记"
        assert "12月17日" in doc_content["markdown"]
        assert len(doc_content["blocks"]) == 3

        # 4. get_doc_outline
        outline = _extract_json(
            await client.call_tool("get_doc_outline", {"target_or_alias": "diary"})
        )
        assert outline["document_id"] == "doxcnDiary123"
        assert outline["headings"] == [{"block_id": "blk_h1", "level": 1, "text": "12月17日"}]
        assert [b["block_id"] for b in outline["blocks"]] == ["blk_h1", "blk_p1", "blk_p2"]


async def test_append_markdown_direct_write_and_audit(
    mcp_server,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_chat_1",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )

    async with Client(mcp_server) as client:
        # With valid turn_token -> attributes actor_open_id & chat_id
        res = _extract_json(
            await client.call_tool(
                "append_markdown",
                {
                    "target_or_alias": "diary",
                    "markdown": "## 新进展\n- 完成 MCP Server",
                    "turn_token": turn.turn_token,
                    "after_block_id": "blk_p1",
                },
            )
        )
        assert res["ok"] is True
        assert res["document_id"] == "doxcnDiary123"
        assert res["after_block_id"] == "blk_p1"

        # Without turn_token -> still executes directly, attributes to local_mcp / ""
        res_local = _extract_json(
            await client.call_tool(
                "append_markdown",
                {
                    "target_or_alias": "diary",
                    "markdown": "本地直接追加",
                },
            )
        )
        assert res_local["ok"] is True

    assert len(fake_docs_service.mutations) == 2
    assert fake_docs_service.mutations[0]["after_block_id"] == "blk_p1"

    logs = state_store.list_recent_audit_logs(limit=10)
    assert len(logs) == 2
    # Most recent first
    assert logs[0].action == "append_markdown"
    assert logs[0].actor_open_id == "local_mcp"
    assert logs[0].chat_id == ""
    assert logs[0].status == "ok"

    assert logs[1].action == "append_markdown"
    assert logs[1].actor_open_id == "ou_owner_1"
    assert logs[1].chat_id == "oc_chat_1"
    assert logs[1].target == "doxcnDiary123"
    assert logs[1].status == "ok"


async def test_append_markdown_authorization_error_logged(
    test_settings: Settings,
    state_store: StateStore,
) -> None:
    restricted = test_settings.model_copy(
        update={
            "docs": test_settings.docs.model_copy(
                update={"restrict_writes_to_configured": True}
            )
        }
    )
    svc = FakeDocsService(restricted)
    server = create_mcp_server(restricted, docs_service=svc, store=state_store)

    async with Client(server) as client:
        res = await client.call_tool(
            "append_markdown",
            {
                "target_or_alias": "https://example.feishu.cn/docx/doxcnDiary123",
                "markdown": "unconfigured url write",
            },
        )
        assert res.is_error is True
        assert "not configured" in res.content[0].text

    assert svc.mutations == []
    logs = state_store.list_recent_audit_logs(limit=5)
    assert logs[0].action == "append_markdown"
    assert logs[0].status == "failed"


async def test_upload_image_allows_workspace_and_media_dir_and_rejects_outside(
    mcp_server,
    test_settings: Settings,
    tmp_workspace: Path,
    tmp_path: Path,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_chat_img",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )

    # 1. File inside configured workspace
    ws_img = tmp_workspace / "charts" / "result.png"
    ws_img.parent.mkdir(parents=True, exist_ok=True)
    ws_img.write_bytes(b"\x89PNG\r\n\x1a\nfake-png")

    # 2. File inside this active turn's media directory
    media_img = test_settings.resolved_media_dir / turn.turn_token / "screenshot.jpg"
    media_img.parent.mkdir(parents=True, exist_ok=True)
    media_img.write_bytes(b"\xff\xd8\xff\xe0fake-jpg")

    # 3. Files OUTSIDE allowed roots
    outside_dir = tmp_path / "outside_secrets"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.png"
    outside_file.write_bytes(b"secret-data")

    # Prefix-confusion sibling directory (workspace_demo_evil vs workspace_demo)
    sibling_prefix_dir = tmp_workspace.parent / f"{tmp_workspace.name}_evil"
    sibling_prefix_dir.mkdir()
    sibling_prefix_file = sibling_prefix_dir / "sneaky.png"
    sibling_prefix_file.write_bytes(b"sneaky-data")

    # Symlink inside workspace escaping to outside_file
    escape_symlink = tmp_workspace / "escape_link.png"
    escape_symlink.symlink_to(outside_file)

    async with Client(mcp_server) as client:
        # Allowed: workspace file
        ok_ws = _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(ws_img),
                    "caption": "训练曲线",
                    "turn_token": turn.turn_token,
                },
            )
        )
        assert ok_ws["ok"] is True
        assert ok_ws["caption"] == "训练曲线"

        # Allowed: media_dir file
        ok_media = _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(media_img),
                    "turn_token": turn.turn_token,
                },
            )
        )
        assert ok_media["ok"] is True

        # Rejected: /etc/hosts
        rej_etc = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": "/etc/hosts",
                "turn_token": turn.turn_token,
            },
        )
        assert rej_etc.is_error is True
        assert "configured workspace" in rej_etc.content[0].text

        # Rejected: sibling temp dir outside workspace/media_dir
        rej_outside = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(outside_file),
                "turn_token": turn.turn_token,
            },
        )
        assert rej_outside.is_error is True

        # Rejected: prefix-confusion sibling dir
        rej_prefix = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(sibling_prefix_file),
                "turn_token": turn.turn_token,
            },
        )
        assert rej_prefix.is_error is True

        # Rejected: path traversal via ..
        rej_traversal = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(tmp_workspace / ".." / "outside_secrets" / "secret.png"),
                "turn_token": turn.turn_token,
            },
        )
        assert rej_traversal.is_error is True

        # Rejected: symlink inside workspace pointing outside
        rej_symlink = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(escape_symlink),
                "turn_token": turn.turn_token,
            },
        )
        assert rej_symlink.is_error is True

        # Rejected: missing file inside workspace
        rej_missing = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(tmp_workspace / "does_not_exist.png"),
                "turn_token": turn.turn_token,
            },
        )
        assert rej_missing.is_error is True
        assert "does not exist" in rej_missing.content[0].text

    # Only the 2 legitimate uploads reached docs_service!
    assert len(fake_docs_service.mutations) == 2
    assert fake_docs_service.mutations[0]["local_image_path"] == str(ws_img.resolve())
    assert fake_docs_service.mutations[1]["local_image_path"] == str(media_img.resolve())

    logs = state_store.list_recent_audit_logs(limit=20)
    ok_logs = [entry for entry in logs if entry.status == "ok"]
    rejected_logs = [entry for entry in logs if entry.status == "rejected"]
    assert len(ok_logs) == 2
    assert all(entry.actor_open_id == "ou_owner_1" and entry.chat_id == "oc_chat_img" for entry in ok_logs)
    assert len(rejected_logs) == 6


async def test_upload_image_rejects_non_image_files_and_spoofed_extensions(
    mcp_server,
    tmp_workspace: Path,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    """Regression test (Medium #3b): reject non-images and validate magic bytes for supported formats."""
    non_images: list[tuple[str, bytes]] = [
        (".env", b"FEISHU_APP_SECRET=super_secret\n"),
        ("feishu_agent.db", b"SQLite format 3\x00" + b"\x00" * 32),
        ("script.py", b"print('hello')\n"),
        ("notes.txt", b"plain text notes"),
        ("private.key", b"-----BEGIN PRIVATE KEY-----\nabc\n"),
        ("spoofed_env.png", b"FEISHU_APP_SECRET=super_secret\n"),
        ("spoofed_db.jpg", b"SQLite format 3\x00" + b"\x00" * 32),
        ("empty.png", b""),
        ("fake.svg", b"FEISHU_APP_SECRET=not_an_svg\n"),
        ("binary.svg", b"<svg>\x00binary</svg>"),
        ("svg_in_txt.txt", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"),
    ]
    valid_images: list[tuple[str, bytes]] = [
        ("ok.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16),
        ("ok.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 16),
        ("ok.gif", b"GIF89a" + b"\x00" * 16),
        ("ok.webp", b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 16),
        ("ok.bmp", b"BM" + b"\x00" * 16),
        ("ok.tiff", b"II*\x00" + b"\x00" * 16),
        ("ok.svg", b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"></svg>'),
    ]

    for name, data in non_images + valid_images:
        (tmp_workspace / name).write_bytes(data)

    async with Client(mcp_server) as client:
        for name, _ in non_images:
            res = await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(tmp_workspace / name),
                },
            )
            assert res.is_error is True, f"Expected non-image '{name}' to be rejected"
            assert "not a supported image file" in res.content[0].text

        for name, _ in valid_images:
            res_ok = _extract_json(
                await client.call_tool(
                    "upload_image_to_doc",
                    {
                        "target_or_alias": "diary",
                        "local_image_path": str(tmp_workspace / name),
                    },
                )
            )
            assert res_ok["ok"] is True

    assert len(fake_docs_service.mutations) == len(valid_images)
    logs = state_store.list_recent_audit_logs(limit=50)
    assert sum(1 for entry in logs if entry.status == "rejected") == len(non_images)
    assert sum(1 for entry in logs if entry.status == "ok") == len(valid_images)


async def test_upload_image_turn_token_scopes_to_active_workspace_and_turn_media_only(
    test_settings: Settings,
    tmp_workspace: Path,
    tmp_path: Path,
    state_store: StateStore,
) -> None:
    """Regression test (Medium #3b): valid turn_token restricts uploads to that turn's workspace & media."""
    other_ws = tmp_path / "other_workspace"
    other_ws.mkdir()

    multi_ws_settings = test_settings.model_copy(
        update={
            "workspaces": WorkspacesConfig(
                default="demo",
                items={
                    "demo": WorkspaceEntry(path=str(tmp_workspace), description="Demo"),
                    "other": WorkspaceEntry(path=str(other_ws), description="Other"),
                },
            )
        }
    )
    svc = FakeDocsService(multi_ws_settings)
    server = create_mcp_server(multi_ws_settings, docs_service=svc, store=state_store)

    turn_a = state_store.create_active_turn(
        chat_id="oc_chat_a",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )
    turn_b = state_store.create_active_turn(
        chat_id="oc_chat_b",
        requester_open_id="ou_owner_2",
        workspace_name="other",
        doc_alias="diary",
    )

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x01" * 16
    demo_img = tmp_workspace / "demo.png"
    demo_img.write_bytes(png_bytes)

    other_ws_img = other_ws / "other.png"
    other_ws_img.write_bytes(png_bytes)

    turn_a_media = multi_ws_settings.resolved_media_dir / turn_a.turn_token / "a.png"
    turn_a_media.parent.mkdir(parents=True, exist_ok=True)
    turn_a_media.write_bytes(png_bytes)

    turn_b_media = multi_ws_settings.resolved_media_dir / turn_b.turn_token / "b.png"
    turn_b_media.parent.mkdir(parents=True, exist_ok=True)
    turn_b_media.write_bytes(png_bytes)

    root_media_img = multi_ws_settings.resolved_media_dir / "shared_root.png"
    root_media_img.write_bytes(png_bytes)

    async with Client(server) as client:
        # Allowed for turn_a: its own workspace ('demo') and its own media subdir
        assert _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(demo_img),
                    "turn_token": turn_a.turn_token,
                },
            )
        )["ok"] is True
        assert _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(turn_a_media),
                    "turn_token": turn_a.turn_token,
                },
            )
        )["ok"] is True

        # Rejected for turn_a: another configured workspace ('other')
        rej_other_ws = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(other_ws_img),
                "turn_token": turn_a.turn_token,
            },
        )
        assert rej_other_ws.is_error is True
        assert "active turn" in rej_other_ws.content[0].text

        # Rejected for turn_a: another turn's media directory
        rej_other_turn_media = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(turn_b_media),
                "turn_token": turn_a.turn_token,
            },
        )
        assert rej_other_turn_media.is_error is True
        assert "active turn" in rej_other_turn_media.content[0].text

        # Rejected for turn_a: file directly under media_dir outside turn_a's folder
        rej_root_media = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(root_media_img),
                "turn_token": turn_a.turn_token,
            },
        )
        assert rej_root_media.is_error is True

        # Rejected: non-empty bogus turn_token cannot downgrade back to all workspaces
        rej_bogus_token = await client.call_tool(
            "upload_image_to_doc",
            {
                "target_or_alias": "diary",
                "local_image_path": str(other_ws_img),
                "turn_token": "turn_bogus_invalid",
            },
        )
        assert rej_bogus_token.is_error is True
        assert "turn_token is invalid or expired" in rej_bogus_token.content[0].text

        # Empty turn_token (local MCP mode): allows any configured workspace and media_dir
        assert _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(other_ws_img),
                    "turn_token": "",
                },
            )
        )["ok"] is True
        assert _extract_json(
            await client.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": str(turn_b_media),
                    "turn_token": "",
                },
            )
        )["ok"] is True

    assert len(svc.mutations) == 4


async def test_propose_replace_and_delete_reject_invalid_or_expired_turn_token(
    mcp_server,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    expired_turn = state_store.create_active_turn(
        chat_id="oc_chat_exp",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
        ttl_seconds=-5,
    )

    async with Client(mcp_server) as client:
        for bad_token in ("", "turn_invalid_token", expired_turn.turn_token):
            res_rep = await client.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "diary",
                    "block_id": "blk_p1",
                    "new_markdown": "新的正文",
                    "turn_token": bad_token,
                },
            )
            assert res_rep.is_error is True
            assert "turn_token" in res_rep.content[0].text

            res_del = await client.call_tool(
                "propose_delete_blocks",
                {
                    "target_or_alias": "diary",
                    "block_ids": ["blk_p1"],
                    "turn_token": bad_token,
                },
            )
            assert res_del.is_error is True
            assert "turn_token" in res_del.content[0].text

    # Nothing mutated, nothing prepared, no approvals created
    assert fake_docs_service.mutations == []
    assert fake_docs_service.prepare_calls == []
    assert state_store.list_pending_approvals("oc_chat_exp") == []

    logs = state_store.list_recent_audit_logs(limit=20)
    assert len(logs) == 6
    assert all(entry.status == "rejected" for entry in logs)


async def test_propose_replace_and_delete_stage_pending_approval_without_mutating(
    mcp_server,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_chat_stage",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )

    async with Client(mcp_server) as client:
        # 1. propose_replace_block
        rep = _extract_json(
            await client.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "diary",
                    "block_id": "blk_p1",
                    "new_markdown": "今天完成了飞书 Agent 第一版！",
                    "turn_token": turn.turn_token,
                    "reason": "更新当日结论",
                },
            )
        )
        assert rep["status"] == "pending_approval"
        rep_id = rep["approval_id"]
        assert rep_id.startswith("apr_")
        assert rep["preview_before"] == "今天开始搭建飞书 Agent。"
        assert rep["preview_after"] == "今天完成了飞书 Agent 第一版！"
        assert f"/confirm {rep_id}" in rep["message"]
        assert "Confirm" in rep["message"]

        # 2. propose_delete_blocks
        dele = _extract_json(
            await client.call_tool(
                "propose_delete_blocks",
                {
                    "target_or_alias": "diary",
                    "block_ids": ["blk_p2"],
                    "turn_token": turn.turn_token,
                    "reason": "删除过期占位段落",
                },
            )
        )
        assert dele["status"] == "pending_approval"
        del_id = dele["approval_id"]
        assert del_id.startswith("apr_")
        assert "blk_p2" in dele["preview_before"]
        assert f"/confirm {del_id}" in dele["message"]

        # Empty block_ids is refused
        bad_del = await client.call_tool(
            "propose_delete_blocks",
            {
                "target_or_alias": "diary",
                "block_ids": [],
                "turn_token": turn.turn_token,
            },
        )
        assert bad_del.is_error is True

    # CRITICAL: document was NEVER mutated!
    assert fake_docs_service.mutations == []
    assert len(fake_docs_service.prepare_calls) == 2

    # Approvals persisted in SQLite and bound to verified turn identity
    stored_rep = state_store.get_pending_approval(rep_id)
    assert stored_rep is not None
    assert stored_rep.chat_id == "oc_chat_stage"
    assert stored_rep.requester_open_id == "ou_owner_1"
    assert stored_rep.action_type == "replace_block"
    assert stored_rep.document_id == "doxcnDiary123"
    assert stored_rep.status == "pending"
    assert "更新当日结论" in stored_rep.summary
    assert stored_rep.payload["block_id"] == "blk_p1"

    stored_del = state_store.get_pending_approval(del_id)
    assert stored_del is not None
    assert stored_del.chat_id == "oc_chat_stage"
    assert stored_del.requester_open_id == "ou_owner_1"
    assert stored_del.action_type == "delete_blocks"
    assert stored_del.payload["block_ids"] == ["blk_p2"]

    logs = state_store.list_recent_audit_logs(limit=10, chat_id="oc_chat_stage")
    assert {entry.action for entry in logs} == {"propose_replace_block", "propose_delete_blocks"}
    assert all(entry.status == "pending" for entry in logs)


async def test_check_approval_status_transitions_and_expiry(
    mcp_server,
    state_store: StateStore,
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_chat_status",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )

    async with Client(mcp_server) as client:
        # Unknown ID
        missing = _extract_json(
            await client.call_tool("check_approval_status", {"approval_id": "apr_missing"})
        )
        assert missing["status"] == "not_found"

        # Create 3 staged approvals to exercise executed / cancelled / expired transitions
        rep1 = _extract_json(
            await client.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "diary",
                    "block_id": "blk_p1",
                    "new_markdown": "v2",
                    "turn_token": turn.turn_token,
                },
            )
        )
        rep2 = _extract_json(
            await client.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "diary",
                    "block_id": "blk_p1",
                    "new_markdown": "v3",
                    "turn_token": turn.turn_token,
                },
            )
        )
        rep3 = _extract_json(
            await client.call_tool(
                "propose_delete_blocks",
                {
                    "target_or_alias": "diary",
                    "block_ids": ["blk_p2"],
                    "turn_token": turn.turn_token,
                },
            )
        )

        # Pending initially
        st1 = _extract_json(
            await client.call_tool("check_approval_status", {"approval_id": rep1["approval_id"]})
        )
        assert st1["status"] == "pending"

        # Transition rep1: pending -> approved -> executed
        assert state_store.transition_approval(
            rep1["approval_id"], expected_status="pending", new_status="approved"
        )
        assert state_store.transition_approval(
            rep1["approval_id"],
            expected_status="approved",
            new_status="executed",
            result_message="Block blk_p1 replaced successfully.",
        )
        st1_done = _extract_json(
            await client.call_tool("check_approval_status", {"approval_id": rep1["approval_id"]})
        )
        assert st1_done["status"] == "executed"
        assert st1_done["result_message"] == "Block blk_p1 replaced successfully."

        # Transition rep2: pending -> cancelled
        assert state_store.transition_approval(
            rep2["approval_id"],
            expected_status="pending",
            new_status="cancelled",
            result_message="Cancelled by user.",
        )
        st2_cancelled = _extract_json(
            await client.call_tool("check_approval_status", {"approval_id": rep2["approval_id"]})
        )
        assert st2_cancelled["status"] == "cancelled"
        assert st2_cancelled["result_message"] == "Cancelled by user."

        # Force rep3 past expiry and verify check_approval_status auto-expires it
        past_iso = iso_utc(utc_now() - timedelta(minutes=5))
        with state_store._lock:
            state_store._conn.execute(
                "UPDATE pending_approvals SET expires_at = ? WHERE approval_id = ?",
                (past_iso, rep3["approval_id"]),
            )
        st3_expired = _extract_json(
            await client.call_tool("check_approval_status", {"approval_id": rep3["approval_id"]})
        )
        assert st3_expired["status"] == "expired"
        assert "expired" in st3_expired["result_message"].lower()


async def test_real_stdio_jsonrpc_zero_stdout_pollution(tmp_path: Path) -> None:
    """End-to-end MCP stdio subprocess test verifying clean JSON-RPC and stderr-only logs."""
    db_path = tmp_path / "stdio_test.db"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("# stdio test\n", encoding="utf-8")

    # Pre-seed an active turn in the shared SQLite DB
    with StateStore(db_path) as store:
        turn = store.create_active_turn(
            chat_id="oc_stdio",
            requester_open_id="ou_stdio_user",
            workspace_name="demo",
            doc_alias="diary",
        )
        turn_token = turn.turn_token

    # Write a tiny stdio launcher script that also simulates a noisy stdout logger
    # (like lark_oapi's 'Lark' logger) BEFORE configure_stderr_logging() runs.
    launcher = tmp_path / "run_fake_stdio_mcp.py"
    launcher.write_text(
        textwrap.dedent(
            f"""\
            import logging
            import sys
            from pathlib import Path

            from feishu_agent.config import (
                AgyConfig,
                AppConfig,
                DocEntry,
                DocsConfig,
                FeishuConfig,
                Settings,
                WorkspaceEntry,
                WorkspacesConfig,
            )
            from feishu_agent.mcp_server import create_mcp_server
            from feishu_agent.mcp_server.server import configure_stderr_logging
            from feishu_agent.models import DocBlockSummary, DocContent, DocRef, PendingApproval
            from feishu_agent.storage.store import StateStore

            # Simulate a noisy third-party library logger bound to sys.stdout (e.g. lark_oapi)
            noisy = logging.getLogger("Lark")
            noisy.addHandler(logging.StreamHandler(sys.stdout))

            class MinimalDocsService:
                def __init__(self, settings: Settings) -> None:
                    self.settings = settings

                def list_configured_docs(self):
                    logging.getLogger("Lark").info("simulated lark log during list_docs")
                    return [{{"alias": "diary", "target": "doxcnStdio1", "description": "Stdio doc"}}]

                def resolve_doc(self, target_or_alias: str) -> DocRef:
                    return DocRef(
                        alias="diary",
                        raw_target=target_or_alias,
                        target_type="docx",
                        token="doxcnStdio1",
                        document_id="doxcnStdio1",
                        title="Stdio Doc",
                    )

                def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent:
                    return DocContent(document_id="doxcnStdio1", title="Stdio Doc", markdown="hello")

                def get_outline(self, target_or_alias: str):
                    return {{"document_id": "doxcnStdio1", "title": "Stdio Doc", "headings": [], "blocks": []}}

                def append_markdown(self, target_or_alias: str, markdown: str, *, parent_block_id=None, after_block_id=None):
                    logging.getLogger("feishu_agent.mcp_server").info("appending markdown over stdio")
                    return {{"ok": True, "document_id": "doxcnStdio1", "created_count": 1}}

                def upload_image_to_doc(self, target_or_alias: str, local_image_path: str, *, caption=None, parent_block_id=None):
                    return {{"ok": True, "document_id": "doxcnStdio1", "image_block_id": "blk_img_1"}}

                def prepare_replace_block(self, target_or_alias: str, block_id: str, new_markdown: str):
                    return {{
                        "document_id": "doxcnStdio1",
                        "doc_label": "Stdio Doc (diary)",
                        "summary": f"Replace {{block_id}}",
                        "preview_before": "old",
                        "preview_after": new_markdown,
                        "payload": {{"document_id": "doxcnStdio1", "block_id": block_id, "new_markdown": new_markdown}},
                    }}

                def prepare_delete_blocks(self, target_or_alias: str, block_ids: list[str]):
                    return {{
                        "document_id": "doxcnStdio1",
                        "doc_label": "Stdio Doc (diary)",
                        "summary": "Delete",
                        "preview_before": "old",
                        "preview_after": "(deleted)",
                        "payload": {{"document_id": "doxcnStdio1", "block_ids": block_ids}},
                    }}

                def execute_approved_action(self, approval: PendingApproval):
                    return {{"ok": True}}

            settings = Settings(
                base_dir=Path({str(tmp_path)!r}),
                config_path=Path({str(cfg_path)!r}),
                app=AppConfig(db_path={str(db_path)!r}, media_dir={str(media_dir)!r}, log_level="INFO"),
                feishu=FeishuConfig(allowed_open_ids=["ou_stdio_user"]),
                workspaces=WorkspacesConfig(
                    default="demo",
                    items={{"demo": WorkspaceEntry(path={str(ws_dir)!r})}},
                ),
                docs=DocsConfig(
                    default="diary",
                    items={{"diary": DocEntry(target="doxcnStdio1", description="Stdio doc")}},
                ),
                agy=AgyConfig(mcp_server_name="feishu-docs"),
            )

            configure_stderr_logging("INFO")
            store = StateStore(settings.resolved_db_path)
            try:
                server = create_mcp_server(settings, docs_service=MinimalDocsService(settings), store=store)
                configure_stderr_logging("INFO")
                server.run(transport="stdio")
            finally:
                store.close()
            """
        ),
        encoding="utf-8",
    )

    # 1. Full MCP protocol session over real stdio pipes
    params = StdioServerParameters(command=sys.executable, args=[str(launcher)])
    async with Client(params) as client:
        listed = await client.list_tools()
        assert len(listed.tools) == 47

        docs = _extract_json(await client.call_tool("list_docs", {}))
        assert docs["default_alias"] == "diary"

        appended = _extract_json(
            await client.call_tool(
                "append_markdown",
                {
                    "target_or_alias": "diary",
                    "markdown": "stdio line",
                    "turn_token": turn_token,
                },
            )
        )
        assert appended["ok"] is True

        staged = _extract_json(
            await client.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "diary",
                    "block_id": "blk_1",
                    "new_markdown": "updated via stdio",
                    "turn_token": turn_token,
                },
            )
        )
        assert staged["status"] == "pending_approval"
        approval_id = staged["approval_id"]

    # Verify cross-process SQLite persistence worked cleanly
    with StateStore(db_path) as store:
        approval = store.get_pending_approval(approval_id)
        assert approval is not None
        assert approval.chat_id == "oc_stdio"
        assert approval.requester_open_id == "ou_stdio_user"

    # 2. Raw wire inspection: feed JSON-RPC initialize + list_docs directly over stdin
    #    and verify EVERY single stdout line is valid JSON-RPC (zero stray text)
    #    while simulated 'Lark' logs appear on stderr.
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(launcher),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "raw-test", "version": "0.1"},
            },
        }
    )
    init_notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    call_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "list_docs", "arguments": {}},
        }
    )
    payload_init = f"{init_req}\n".encode()
    proc.stdin.write(payload_init)
    await proc.stdin.drain()

    raw_line_1 = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
    frame_1 = json.loads(raw_line_1.decode("utf-8"))
    assert frame_1["jsonrpc"] == "2.0"
    assert frame_1["id"] == 1

    payload_call = f"{init_notif}\n{call_req}\n".encode()
    proc.stdin.write(payload_call)
    await proc.stdin.drain()

    raw_line_2 = await asyncio.wait_for(proc.stdout.readline(), timeout=15)
    frame_2 = json.loads(raw_line_2.decode("utf-8"))
    assert frame_2["jsonrpc"] == "2.0"
    assert frame_2["id"] == 2
    assert frame_2["result"]["structuredContent"]["default_alias"] == "diary"

    proc.stdin.close()
    await proc.stdin.wait_closed()
    remaining_stdout, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=15)
    # Any trailing stdout lines (if any) must also be valid JSON-RPC — zero plain log lines!
    for trailing in remaining_stdout.decode("utf-8").splitlines():
        if trailing.strip():
            assert json.loads(trailing).get("jsonrpc") == "2.0"

    stderr_text = stderr_bytes.decode("utf-8")
    assert "simulated lark log during list_docs" in stderr_text


def test_configure_stderr_logging_redirects_stdout_handlers() -> None:
    test_logger = logging.getLogger("test_stdout_redirect_logger")
    stdout_handler = logging.StreamHandler(sys.stdout)
    test_logger.addHandler(stdout_handler)
    try:
        configure_stderr_logging("DEBUG")
        assert stdout_handler.stream is sys.stderr
    finally:
        test_logger.removeHandler(stdout_handler)


def test_run_mcp_server_wires_store_and_runs_stdio(
    test_settings: Settings,
    fake_docs_service: FakeDocsService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from feishu_agent.mcp_server import server as server_mod

    ran_transports: list[str] = []

    class StubMCPServer:
        name = "feishu-docs"

        def run(self, transport: str = "stdio", **_: Any) -> None:
            ran_transports.append(transport)

    monkeypatch.setattr(
        server_mod,
        "_build_default_docs_service",
        lambda *_a, **_kw: fake_docs_service,
    )
    monkeypatch.setattr(server_mod, "create_mcp_server", lambda *a, **kw: StubMCPServer())

    server_mod.run_mcp_server(test_settings)
    assert ran_transports == ["stdio"]
    assert test_settings.resolved_db_path.is_file()


async def test_module_entrypoint_help() -> None:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "feishu_agent.mcp_server.server",
        "--help",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
    assert proc.returncode == 0
    assert "--config" in stdout_bytes.decode("utf-8")


async def test_send_image_to_chat_routing_security_and_extra_dirs(
    test_settings: Settings,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """Verify send_image_to_chat enforces turn_token, strips ::thread::, forwards reply_in_thread, and validates roots/magic."""
    extra_dir = tmp_path / "pictures"
    extra_dir.mkdir()
    brain_app_dir = tmp_path / "agy_home"
    brain_img = brain_app_dir / "brain" / "conv_1" / "generated.png"
    brain_img.parent.mkdir(parents=True)
    brain_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    pic_img = extra_dir / "icon.png"
    pic_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    ws_root = test_settings.resolve_workspace_path("demo")
    ws_img = ws_root / "plot.png"
    ws_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    ws_svg = ws_root / "vector.svg"
    ws_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")

    ws_spoof = ws_root / "fake.png"
    ws_spoof.write_text("NOT A PNG SECRET", encoding="utf-8")

    outside_img = tmp_path / "outside_secret.png"
    outside_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    settings = test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(
                update={"send_image_allowed_dirs": [str(extra_dir)]}
            ),
            "conversations": test_settings.conversations.model_copy(
                update={"app_data_dirs": [str(brain_app_dir)]}
            ),
        }
    )
    fake_docs = FakeDocsService(settings)
    server = create_mcp_server(settings, docs_service=fake_docs, store=state_store)

    turn = state_store.create_active_turn(
        chat_id="oc_group_99::thread::om_root_42",
        requester_open_id="ou_allowed_user",
        workspace_name="demo",
        doc_alias="",
        reply_to_message_id="om_root_42",
        reply_in_thread=True,
    )

    # Also test cross-turn media isolation even if media_dir parent is in send_image_allowed_dirs
    other_turn_img = settings.resolved_media_dir / "turn_other" / "private.png"
    other_turn_img.parent.mkdir(parents=True, exist_ok=True)
    other_turn_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    async with Client(server) as client:
        # 1. Missing/invalid turn_token rejected
        bad_tok = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(ws_img), "turn_token": "turn_invalid"},
        )
        assert bad_tok.is_error is True
        assert "turn_token" in bad_tok.content[0].text

        # 2. Workspace PNG succeeds, strips ::thread:: and preserves reply_in_thread
        res_ws = _extract_json(
            await client.call_tool(
                "send_image_to_chat",
                {
                    "local_image_path": str(ws_img),
                    "turn_token": turn.turn_token,
                    "caption": "Loss plot",
                },
            )
        )
        assert res_ws["status"] == "ok"
        assert res_ws["chat_id"] == "oc_group_99"
        assert res_ws["reply_in_thread"] is True
        assert fake_docs.mutations[-1]["reply_to_message_id"] == "om_root_42"
        assert fake_docs.mutations[-1]["caption"] == "Loss plot"

        # 3. Conversation brain/ generated PNG succeeds
        res_brain = _extract_json(
            await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(brain_img), "turn_token": turn.turn_token},
            )
        )
        assert res_brain["status"] == "ok"
        assert res_brain["file_name"] == "generated.png"

        # 4. Configured send_image_allowed_dirs PNG succeeds
        res_pic = _extract_json(
            await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(pic_img), "turn_token": turn.turn_token},
            )
        )
        assert res_pic["status"] == "ok"

        # 5. SVG rejected for IM image upload
        svg_res = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(ws_svg), "turn_token": turn.turn_token},
        )
        assert svg_res.is_error is True
        assert "not a supported image file" in svg_res.content[0].text

        # 6. Spoofed non-PNG rejected
        spoof_res = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(ws_spoof), "turn_token": turn.turn_token},
        )
        assert spoof_res.is_error is True

        # 7. Outside allowed dirs rejected
        out_res = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(outside_img), "turn_token": turn.turn_token},
        )
        assert out_res.is_error is True
        assert "Refused" in out_res.content[0].text

    # 8. Cross-turn media isolation even when parent of media_dir is explicitly allowed
    broad_settings = settings.model_copy(
        update={
            "feishu": settings.feishu.model_copy(
                update={"send_image_allowed_dirs": [str(settings.resolved_media_dir.parent)]}
            )
        }
    )
    broad_server = create_mcp_server(broad_settings, docs_service=fake_docs, store=state_store)
    async with Client(broad_server) as client:
        cross_res = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(other_turn_img), "turn_token": turn.turn_token},
        )
        assert cross_res.is_error is True
        assert "belong to the active turn" in cross_res.content[0].text

    logs = state_store.list_recent_audit_logs(limit=20)
    assert any(log.action == "send_image_to_chat" and log.status == "ok" for log in logs)
    assert any(log.action == "send_image_to_chat" and log.status == "rejected" for log in logs)


async def test_allow_all_local_files_permits_valid_images_but_keeps_magic_and_turn_isolation(
    test_settings: Settings,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    """When agy.allow_all_local_files=True, valid local images anywhere are accepted while secrets remain blocked."""
    from feishu_agent.agy.prompt_builder import PromptBuilder

    relaxed = test_settings.model_copy(
        update={
            "agy": test_settings.agy.model_copy(
                update={
                    "sandbox": False,
                    "allow_all_local_files": True,
                    "dangerously_skip_permissions": True,
                }
            )
        }
    )
    fake_docs = FakeDocsService(relaxed)
    outside_dir = tmp_path / "anywhere_debug"
    outside_dir.mkdir()
    outside_png = outside_dir / "debug_plot.png"
    outside_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    outside_secret = outside_dir / ".env"
    outside_secret.write_text("SECRET=123\n", encoding="utf-8")
    turn = state_store.create_active_turn(
        chat_id="oc_chat_relaxed",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )
    server = create_mcp_server(relaxed, docs_service=fake_docs, store=state_store)
    async with Client(server) as client:
        ok_res = _extract_json(
            await client.call_tool(
                "send_image_to_chat",
                {"local_image_path": str(outside_png), "turn_token": turn.turn_token},
            )
        )
        assert ok_res["status"] == "ok"

        # Non-image secret files remain strictly blocked by magic-byte validation!
        bad_secret = await client.call_tool(
            "send_image_to_chat",
            {"local_image_path": str(outside_secret), "turn_token": turn.turn_token},
        )
        assert bad_secret.is_error is True
        assert "not a supported image file" in bad_secret.content[0].text

    prompt = PromptBuilder(relaxed).build_turn_prompt(
        user_text="帮我调试代码并通知另一个会话",
        chat_id="oc_chat_relaxed",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        workspace_path=tmp_path,
        doc_alias="",
        doc_target=None,
        turn_token=turn.turn_token,
        attachments=[],
        configured_docs=[],
    )
    assert "DIRECT EXECUTION PRINCIPLE" in prompt
    assert "Solve user requests directly yourself" in prompt
    assert "Do NOT forward or bounce routine tasks" in prompt
    assert "Sandbox is disabled" in prompt
    assert "workspace boundaries" not in prompt
    assert "wait=False" in prompt
    assert "tmux" in prompt


# ---------------------------------------------------------------------------
# start_feishu_goal / GoalTask card_message_id & phase_history persistence
# ---------------------------------------------------------------------------


def _parse_iso(value: str):
    from datetime import datetime

    return datetime.fromisoformat(value)


async def test_start_feishu_goal_defaults_and_custom_options(
    mcp_server, state_store: StateStore
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_goal_chat",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
        reply_to_message_id="om_root_1",
        reply_in_thread=True,
    )
    async with Client(mcp_server) as client:
        before = utc_now()
        res = _extract_json(
            await client.call_tool(
                "start_feishu_goal",
                {"goal_prompt": "  盯着训练直到 loss < 0.1  ", "turn_token": turn.turn_token},
            )
        )
        assert res["status"] == "started"
        assert res["task_kind"] == "goal"
        assert res["interval_seconds"] == 900
        assert res["max_iterations"] == 0
        assert res["replaced_goal_ids"] == []
        assert res["reply_in_thread"] is True
        assert res["interval_human"]
        assert "Goal card" in res["note"]
        next_dt = _parse_iso(res["next_run_at"])
        assert before + timedelta(seconds=890) <= next_dt <= utc_now() + timedelta(seconds=910)

        goal = state_store.get_goal_task(res["goal_id"])
        assert goal is not None
        assert goal.task_kind == "goal"
        assert goal.goal_prompt == "盯着训练直到 loss < 0.1"
        assert goal.session_key == "oc_goal_chat"
        assert goal.reply_to_message_id == "om_root_1"
        assert goal.reply_in_thread is True
        assert goal.last_summary == ""
        assert goal.phase_history == []
        assert goal.card_message_id is None

        # Custom interval + immediate first check + initial summary (replacing the first goal)
        res_now = _extract_json(
            await client.call_tool(
                "start_feishu_goal",
                {
                    "goal_prompt": "监督部署",
                    "turn_token": turn.turn_token,
                    "interval": "5m",
                    "first_check_delay": "now",
                    "initial_summary": "  当前 epoch 3/10  ",
                    "max_iterations": 12,
                    "replace_existing": True,
                },
            )
        )
        assert res_now["interval_seconds"] == 300
        assert res_now["max_iterations"] == 12
        assert res_now["replaced_goal_ids"] == [res["goal_id"]]
        assert _parse_iso(res_now["next_run_at"]) <= utc_now()
        goal_now = state_store.get_goal_task(res_now["goal_id"])
        assert goal_now is not None
        assert goal_now.last_summary == "当前 epoch 3/10"
        assert len(goal_now.phase_history) == 1
        seed = goal_now.phase_history[0]
        assert seed["iter"] == 0
        assert seed["outcome"] == "startup"
        assert seed["summary"] == "当前 epoch 3/10"
        assert seed["tool_calls_count"] == 0

        # first_check_delay="5m" schedules relative to now regardless of interval
        before_delay = utc_now()
        res_delay = _extract_json(
            await client.call_tool(
                "start_feishu_goal",
                {
                    "goal_prompt": "监督爬虫",
                    "turn_token": turn.turn_token,
                    "interval": "1h",
                    "first_check_delay": "5m",
                    "replace_existing": True,
                },
            )
        )
        assert res_delay["interval_seconds"] == 3600
        delay_dt = _parse_iso(res_delay["next_run_at"])
        assert before_delay + timedelta(seconds=295) <= delay_dt
        assert delay_dt <= utc_now() + timedelta(seconds=305)

        bad_interval = await client.call_tool(
            "start_feishu_goal",
            {"goal_prompt": "x", "turn_token": turn.turn_token, "interval": "soon"},
        )
        assert bad_interval.is_error is True
        assert "Invalid interval" in bad_interval.content[0].text

        bad_token = await client.call_tool(
            "start_feishu_goal",
            {"goal_prompt": "x", "turn_token": "turn_bogus"},
        )
        assert bad_token.is_error is True

        listed = _extract_json(
            await client.call_tool("list_feishu_alarms", {"turn_token": turn.turn_token})
        )
        assert listed["count"] == 1
        assert listed["items"][0]["alarm_id"] == res_delay["goal_id"]
        assert "card_message_id" in listed["items"][0]


async def test_start_feishu_goal_conflicts_and_replace(
    mcp_server, state_store: StateStore
) -> None:
    turn = state_store.create_active_turn(
        chat_id="oc_goal_conflict",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )
    async with Client(mcp_server) as client:
        reminder = _extract_json(
            await client.call_tool(
                "schedule_feishu_alarm",
                {
                    "message_or_prompt": "喝水",
                    "turn_token": turn.turn_token,
                    "delay": "30m",
                    "mode": "remind",
                },
            )
        )
        # Unrelated reminder must not block /goal
        first = _extract_json(
            await client.call_tool(
                "start_feishu_goal",
                {"goal_prompt": "监督训练 A", "turn_token": turn.turn_token},
            )
        )
        assert first["replaced_goal_ids"] == []

        dup = await client.call_tool(
            "start_feishu_goal",
            {"goal_prompt": "监督训练 B", "turn_token": turn.turn_token},
        )
        assert dup.is_error is True
        text = dup.content[0].text
        assert first["goal_id"] in text
        assert "replace_existing" in text

        second = _extract_json(
            await client.call_tool(
                "start_feishu_goal",
                {
                    "goal_prompt": "监督训练 B",
                    "turn_token": turn.turn_token,
                    "replace_existing": True,
                },
            )
        )
        assert second["replaced_goal_ids"] == [first["goal_id"]]

    old = state_store.get_goal_task(first["goal_id"])
    assert old is not None and old.status == "cancelled"
    assert old.last_note == "Replaced via start_feishu_goal"
    new = state_store.get_goal_task(second["goal_id"])
    assert new is not None and new.status == "active"
    rem = state_store.get_goal_task(reminder["alarm_id"])
    assert rem is not None and rem.status == "active" and rem.task_kind == "reminder"


def test_goal_tasks_migration_adds_card_message_id_and_history(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE goal_tasks (
            goal_id TEXT PRIMARY KEY,
            task_kind TEXT NOT NULL DEFAULT 'goal',
            session_key TEXT NOT NULL,
            feishu_chat_id TEXT NOT NULL,
            reply_to_message_id TEXT,
            reply_in_thread INTEGER NOT NULL DEFAULT 0,
            requester_open_id TEXT NOT NULL,
            goal_prompt TEXT NOT NULL,
            status TEXT NOT NULL,
            interval_seconds INTEGER NOT NULL DEFAULT 900,
            max_iterations INTEGER NOT NULL DEFAULT 0,
            iteration_count INTEGER NOT NULL DEFAULT 0,
            consecutive_failures INTEGER NOT NULL DEFAULT 0,
            next_run_at TEXT NOT NULL,
            last_run_at TEXT,
            last_summary TEXT NOT NULL DEFAULT '',
            last_note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO goal_tasks (
            goal_id, session_key, feishu_chat_id, requester_open_id, goal_prompt, status,
            next_run_at, created_at, updated_at
        ) VALUES ('goal_legacy', 'oc_x', 'oc_x', 'ou_1', 'legacy goal', 'active',
                  '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                  '2026-01-01T00:00:00+00:00');
        """
    )
    conn.close()

    store = StateStore(db_path)
    try:
        legacy = store.get_goal_task("goal_legacy")
        assert legacy is not None
        assert legacy.card_message_id is None
        assert legacy.phase_history == []
        store._migrate_schema()  # idempotent re-run must not fail

        updated = store.update_goal_task("goal_legacy", card_message_id="om_card_1")
        assert updated is not None and updated.card_message_id == "om_card_1"

        history = [{"iter": i, "outcome": "progress", "summary": f"s{i}"} for i in range(25)]
        updated = store.update_goal_task("goal_legacy", phase_history=history)
        assert updated is not None
        assert len(updated.phase_history) == 20
        assert updated.phase_history[0]["iter"] == 5
        assert updated.phase_history[-1]["iter"] == 24
    finally:
        store.close()

    reopened = StateStore(db_path)
    try:
        again = reopened.get_goal_task("goal_legacy")
        assert again is not None
        assert again.card_message_id == "om_card_1"
        assert len(again.phase_history) == 20
        # Corrupted JSON degrades safely to []
        reopened._conn.execute(
            "UPDATE goal_tasks SET history_json = 'not-json' WHERE goal_id = 'goal_legacy'"
        )
        broken = reopened.get_goal_task("goal_legacy")
        assert broken is not None and broken.phase_history == []

        created = reopened.create_goal_task(
            session_key="oc_y",
            feishu_chat_id="oc_y",
            requester_open_id="ou_1",
            goal_prompt="new goal",
            card_message_id="om_card_2",
            last_summary="seed",
            phase_history=[{"iter": 0, "outcome": "startup", "summary": "seed"}],
        )
        fetched = reopened.get_goal_task(created.goal_id)
        assert fetched is not None
        assert fetched.card_message_id == "om_card_2"
        assert fetched.last_summary == "seed"
        assert fetched.phase_history == [{"iter": 0, "outcome": "startup", "summary": "seed"}]
    finally:
        reopened.close()


def test_prompt_builder_includes_start_feishu_goal_guidance(
    test_settings: Settings, tmp_path: Path
) -> None:
    from feishu_agent.agy.prompt_builder import PromptBuilder

    prompt = PromptBuilder(test_settings).build_turn_prompt(
        user_text="用 goal 盯着训练直到跑完",
        chat_id="oc_chat_goal",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        workspace_path=tmp_path,
        doc_alias="",
        doc_target=None,
        turn_token="turn_abc",
        attachments=[],
        configured_docs=[],
    )
    assert "start_feishu_swarm" in prompt
    assert "start_feishu_goal" in prompt
    assert "DEFAULT to `start_feishu_goal`" in prompt
    assert "initial_summary" in prompt
    assert "schedule_feishu_alarm" in prompt
    assert "track the delegated work until completion with `start_feishu_goal` by default" in prompt


async def test_embedded_streamable_http_singleton_multi_client_and_restart_resilience(
    test_settings: Settings,
    fake_docs_service: FakeDocsService,
    state_store: StateStore,
) -> None:
    """Verify singleton Streamable HTTP MCP serves concurrent clients and survives server restarts."""
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from feishu_agent.mcp_server import EmbeddedMcpHttpServer

    turn = state_store.create_active_turn(
        chat_id="oc_http_chat",
        requester_open_id="ou_http_owner",
        workspace_name="demo",
        doc_alias="diary",
    )

    server = EmbeddedMcpHttpServer(
        test_settings,
        docs_service=fake_docs_service,
        store=state_store,
        host="127.0.0.1",
        port=0,
        path="/mcp",
        stateless=True,
    )
    server.start()
    bound_port = server.bound_port
    endpoint = server.endpoint_url
    try:
        # 1. Health endpoint reports singleton server metadata
        health_resp = httpx.get(server.health_url, timeout=3.0)
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["server_name"] == "feishu-docs"
        assert health_data["transport"] == "streamable-http"
        assert health_data["stateless"] is True

        # 2. Two independent MCP Streamable HTTP clients share the single server & StateStore
        async def _call_from_client(markdown_line: str) -> tuple[int, dict[str, Any]]:
            async with (
                streamable_http_client(endpoint) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                tools_resp = await session.list_tools()
                call_resp = await session.call_tool(
                    "append_markdown",
                    {
                        "target_or_alias": "diary",
                        "markdown": markdown_line,
                        "turn_token": turn.turn_token,
                    },
                )
                return len(tools_resp.tools), _extract_json(call_resp)

        (count_a, res_a), (count_b, res_b) = await asyncio.gather(
            _call_from_client("HTTP Client A"),
            _call_from_client("HTTP Client B"),
        )
        assert count_a == 47
        assert count_b == 47
        assert res_a["ok"] is True
        assert res_b["ok"] is True
        assert len(fake_docs_service.mutations) == 2

        logs = state_store.list_recent_audit_logs(limit=10)
        assert len(logs) == 2
        assert all(
            entry.actor_open_id == "ou_http_owner" and entry.chat_id == "oc_http_chat"
            for entry in logs
        )
    finally:
        server.stop()

    # 3. Stateless HTTP survives full server restart on the same port without 404 session errors
    restarted = EmbeddedMcpHttpServer(
        test_settings,
        docs_service=fake_docs_service,
        store=state_store,
        host="127.0.0.1",
        port=bound_port,
        path="/mcp",
        stateless=True,
    )
    with restarted:
        raw_resp = httpx.post(
            restarted.endpoint_url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": "list_docs", "arguments": {}},
            },
            timeout=5.0,
        )
        assert raw_resp.status_code == 200
        assert "diary" in raw_resp.text

