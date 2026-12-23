"""Comprehensive tests for Markdown<->Docx conversion, FeishuDocService, MediaManager, and LarkFeishuClient."""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import lark_oapi as lark
import pytest

from feishu_agent.config import Settings
from feishu_agent.exceptions import (
    AuthorizationError,
    ConfigError,
    DocumentAccessError,
    FeishuAPIError,
)
from feishu_agent.feishu.client import LarkFeishuClient
from feishu_agent.feishu.docs_service import (
    MAX_IMAGE_SIZE_BYTES,
    FeishuDocService,
    parse_doc_target,
)
from feishu_agent.feishu.markdown_to_docx import (
    CODE_LANGUAGE_MAP,
    TABLE_ALIGN_CENTER,
    TABLE_ALIGN_LEFT,
    TABLE_ALIGN_RIGHT,
    build_table_descendant_payloads,
    docx_blocks_to_markdown,
    markdown_inline_to_elements,
    markdown_to_docx_blocks,
    summarize_blocks,
)
from feishu_agent.feishu.media import MediaManager, sanitize_filename, sanitize_path_segment
from feishu_agent.models import IncomingMessage, PendingApproval
from feishu_agent.protocols import DocsServiceProtocol, FeishuClientProtocol
from tests.conftest import FakeFeishuClient


def _make_approval(
    prepared: dict[str, Any],
    *,
    approval_id: str = "apr_test01",
    chat_id: str = "oc_chat_1",
    requester_open_id: str = "ou_owner_1",
) -> PendingApproval:
    return PendingApproval(
        approval_id=approval_id,
        chat_id=chat_id,
        requester_open_id=requester_open_id,
        action_type=prepared["action_type"],
        document_id=prepared["document_id"],
        doc_label=prepared["doc_label"],
        summary=prepared["summary"],
        preview_before=prepared["preview_before"],
        preview_after=prepared["preview_after"],
        payload=prepared["payload"],
        status="approved",
        created_at="2026-12-17T00:00:00+00:00",
        expires_at="2026-12-17T00:30:00+00:00",
        updated_at="2026-12-17T00:01:00+00:00",
    )


def _mock_sdk_response(
    *,
    success: bool = True,
    code: int = 0,
    msg: str = "ok",
    log_id: str = "log_abc123",
    data: Any = None,
    file_bytes: bytes | None = None,
    raw_content: bytes | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.success.return_value = success
    resp.code = code
    resp.msg = msg
    resp.get_log_id.return_value = log_id
    resp.get_troubleshooter.return_value = None
    resp.data = data
    resp.file = io.BytesIO(file_bytes) if file_bytes is not None else None
    resp.raw = SimpleNamespace(content=raw_content) if raw_content is not None else None
    return resp


# ======================================================================
# 1. Markdown <-> Docx Conversion & Block Summaries
# ======================================================================
class TestMarkdownToDocx:
    def test_inline_styles_and_links(self) -> None:
        text = (
            "Normal **bold** *italic* ***both*** ~~strike~~ `code` "
            "and [Feishu](https://open.feishu.cn/docs?x=1) plus foo_bar_baz and a * b * c"
        )
        elems = markdown_inline_to_elements(text)
        assert elems
        assert all(e["text_run"]["content"] != "" for e in elems)

        by_content = {e["text_run"]["content"]: e["text_run"].get("text_element_style", {}) for e in elems}
        assert by_content["bold"] == {"bold": True}
        assert by_content["italic"] == {"italic": True}
        assert by_content["both"] == {"bold": True, "italic": True}
        assert by_content["strike"] == {"strikethrough": True}
        assert by_content["code"] == {"inline_code": True}
        assert by_content["Feishu"] == {
            "link": {"url": "https%3A%2F%2Fopen.feishu.cn%2Fdocs%3Fx%3D1"}
        }
        # Underscores inside identifiers and spaced asterisks stay plain text
        plain_joined = "".join(
            e["text_run"]["content"]
            for e in elems
            if not e["text_run"].get("text_element_style")
        )
        assert "foo_bar_baz" in plain_joined
        assert "a * b * c" in plain_joined

    def test_inline_code_preserves_markdown_literally_and_empty_never_emits(self) -> None:
        assert markdown_inline_to_elements("") == []
        elems = markdown_inline_to_elements("Run `**not_bold**` and \\*literal\\*")
        assert elems[1]["text_run"] == {
            "content": "**not_bold**",
            "text_element_style": {"inline_code": True},
        }
        assert elems[2]["text_run"]["content"] == " and *literal*"

    def test_all_block_types_and_no_empty_elements(self) -> None:
        md = """
# Heading 1
## Heading 2
### Heading 3
#### Heading 4
##### Heading 5
###### Heading 6

A paragraph with **bold** and [link](https://example.com).

- Bullet one
* Bullet two

1. First item
2. Second item

- [ ] Unchecked task
- [x] Completed task

```python
def add(a: int, b: int) -> int:
    return a + b
```

> Quoted line 1
> Quoted line 2

---
"""
        blocks = markdown_to_docx_blocks(md)
        types = [b["block_type"] for b in blocks]
        assert types == [
            3, 4, 5, 6, 7, 8,  # headings 1..6
            2,                 # paragraph
            12, 12,            # bullets
            13, 13,            # ordered
            17, 17,            # todos
            14,                # code
            15,                # quote
            22,                # divider
        ]

        assert blocks[11]["todo"]["style"]["done"] is False
        assert blocks[12]["todo"]["style"]["done"] is True
        assert blocks[13]["code"]["style"]["language"] == CODE_LANGUAGE_MAP["python"]
        assert "def add" in blocks[13]["code"]["elements"][0]["text_run"]["content"]
        assert blocks[15] == {"block_type": 22, "divider": {}}

        # Ensure no text block ever carries an empty elements list or empty text_run
        for blk in blocks:
            if blk["block_type"] == 22:
                continue
            for val in blk.values():
                if isinstance(val, dict) and "elements" in val:
                    assert len(val["elements"]) > 0
                    for elem in val["elements"]:
                        assert elem["text_run"]["content"] != ""

    def test_empty_markdown_and_empty_code_block(self) -> None:
        assert markdown_to_docx_blocks("") == []
        assert markdown_to_docx_blocks("   \n\n  ") == []

        empty_code = markdown_to_docx_blocks("```bash\n```")
        assert len(empty_code) == 1
        assert empty_code[0]["block_type"] == 14
        assert empty_code[0]["code"]["style"]["language"] == CODE_LANGUAGE_MAP["bash"]
        assert empty_code[0]["code"]["elements"][0]["text_run"]["content"] != ""

    def test_docx_blocks_round_trip_and_tree_order(self) -> None:
        md = (
            "# Weekly Plan\n\n"
            "Focus on **quality** and `tests` via [Docs](https://example.com/a).\n\n"
            "- Item A\n"
            "- Item B\n\n"
            "1. Step one\n"
            "2. Step two\n\n"
            "- [ ] Pending\n"
            "- [x] Done\n\n"
            "```python\nprint('hi')\n```\n\n"
            "> Important note\n\n"
            "---"
        )
        blocks = markdown_to_docx_blocks(md)
        rendered_flat = docx_blocks_to_markdown(blocks)
        assert rendered_flat == md

        # Verify tree order via `children` takes precedence over raw array ordering
        tree_blocks = [
            {
                "block_id": "doc_1",
                "parent_id": "",
                "block_type": 1,
                "page": {"elements": [{"text_run": {"content": "Title"}}]},
                "children": ["b_first", "b_second"],
            },
            {
                "block_id": "b_second",
                "parent_id": "doc_1",
                "block_type": 2,
                "text": {"elements": [{"text_run": {"content": "Second"}}]},
                "children": [],
            },
            {
                "block_id": "b_nested",
                "parent_id": "b_first",
                "block_type": 12,
                "bullet": {"elements": [{"text_run": {"content": "Child bullet"}}]},
                "children": [],
            },
            {
                "block_id": "b_first",
                "parent_id": "doc_1",
                "block_type": 12,
                "bullet": {"elements": [{"text_run": {"content": "Parent bullet"}}]},
                "children": ["b_nested"],
            },
        ]
        rendered_tree = docx_blocks_to_markdown(tree_blocks)
        assert rendered_tree == "- Parent bullet\n  - Child bullet\n\nSecond"

        summaries = summarize_blocks(tree_blocks)
        assert [(s.block_id, s.block_type_name, s.level) for s in summaries] == [
            ("doc_1", "page", 0),
            ("b_first", "bullet", 1),
            ("b_nested", "bullet", 2),
            ("b_second", "text", 1),
        ]

    def test_render_special_blocks_image_file_callout_table(self) -> None:
        blocks = [
            {
                "block_id": "root",
                "parent_id": "",
                "block_type": 1,
                "page": {"elements": [{"text_run": {"content": "Doc"}}]},
                "children": ["img1", "file1", "qc1", "tbl1"],
            },
            {"block_id": "img1", "parent_id": "root", "block_type": 27, "image": {"token": "tok_img"}},
            {"block_id": "file1", "parent_id": "root", "block_type": 23, "file": {"name": "spec.pdf"}},
            {
                "block_id": "qc1",
                "parent_id": "root",
                "block_type": 34,
                "quote_container": {},
                "children": ["qc_p1"],
            },
            {
                "block_id": "qc_p1",
                "parent_id": "qc1",
                "block_type": 2,
                "text": {"elements": [{"text_run": {"content": "Inside quote container"}}]},
            },
            {
                "block_id": "tbl1",
                "parent_id": "root",
                "block_type": 31,
                "table": {
                    "cells": ["c1", "c2", "c3", "c4"],
                    "property": {"row_size": 2, "column_size": 2},
                },
                "children": ["c1", "c2", "c3", "c4"],
            },
            {"block_id": "c1", "parent_id": "tbl1", "block_type": 32, "children": ["c1_t"]},
            {"block_id": "c2", "parent_id": "tbl1", "block_type": 32, "children": ["c2_t"]},
            {"block_id": "c3", "parent_id": "tbl1", "block_type": 32, "children": ["c3_t"]},
            {"block_id": "c4", "parent_id": "tbl1", "block_type": 32, "children": ["c4_t"]},
            {"block_id": "c1_t", "parent_id": "c1", "block_type": 2, "text": {"elements": [{"text_run": {"content": "Col A"}}]}},
            {"block_id": "c2_t", "parent_id": "c2", "block_type": 2, "text": {"elements": [{"text_run": {"content": "Col B"}}]}},
            {"block_id": "c3_t", "parent_id": "c3", "block_type": 2, "text": {"elements": [{"text_run": {"content": "1"}}]}},
            {"block_id": "c4_t", "parent_id": "c4", "block_type": 2, "text": {"elements": [{"text_run": {"content": "2"}}]}},
        ]
        md = docx_blocks_to_markdown(blocks)
        assert "![image](feishu-image://tok_img)" in md
        assert "[file: spec.pdf]" in md
        assert "> Inside quote container" in md
        assert "| Col A | Col B |" in md
        assert "| 1 | 2 |" in md


# ======================================================================
# 2. Target Parsing, Resolution, Read/Outline & Write Restrictions
# ======================================================================
class TestFeishuDocService:
    def test_protocol_conformance(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)
        assert isinstance(svc, DocsServiceProtocol)
        assert isinstance(fake_feishu_client, FeishuClientProtocol)

    def test_parse_doc_target_variants(self) -> None:
        ref1 = parse_doc_target("https://example.feishu.cn/docx/doxcnAbc123?from=copylink#sec")
        assert ref1.target_type == "docx"
        assert ref1.token == "doxcnAbc123"
        assert ref1.document_id == "doxcnAbc123"

        ref2 = parse_doc_target("<https://team.larksuite.com/docs/doccnLegacy99/>")
        assert ref2.target_type == "docx"
        assert ref2.document_id == "doccnLegacy99"

        ref3 = parse_doc_target("https://example.feishu.cn/wiki/wikcnNode456?table=1")
        assert ref3.target_type == "wiki"
        assert ref3.token == "wikcnNode456"
        assert ref3.document_id is None

        ref4 = parse_doc_target("doxcnRawToken789")
        assert ref4.target_type == "docx"
        assert ref4.document_id == "doxcnRawToken789"
        assert ref4.url is None

        with pytest.raises(DocumentAccessError):
            parse_doc_target("")
        with pytest.raises(DocumentAccessError):
            parse_doc_target("https://example.feishu.cn/sheets/shtcnUnsupported")
        with pytest.raises(DocumentAccessError):
            parse_doc_target("not a valid target!")

    def test_resolve_alias_docx_and_wiki_including_non_docx_rejection(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        listed = svc.list_configured_docs()
        assert {d["alias"] for d in listed} == {"diary", "weekly"}

        # Alias -> docx
        diary_ref = svc.resolve_doc("diary")
        assert diary_ref.alias == "diary"
        assert diary_ref.document_id == "doxcnDiary123"

        # Default fallback when empty
        default_ref = svc.resolve_doc("")
        assert default_ref.alias == "diary"
        assert default_ref.document_id == "doxcnDiary123"

        # Alias -> wiki -> resolved docx obj_token
        weekly_ref = svc.resolve_doc("weekly")
        assert weekly_ref.alias == "weekly"
        assert weekly_ref.target_type == "wiki"
        assert weekly_ref.document_id == "doxcnWeekly789"
        assert weekly_ref.title == "周报汇总"

        # Direct pasted Wiki URL with non-docx obj_type rejected cleanly
        fake_feishu_client.wiki_nodes["wikcnSheet999"] = {
            "node_token": "wikcnSheet999",
            "obj_token": "shtcn999",
            "obj_type": "sheet",
            "title": "Metrics Sheet",
        }
        with pytest.raises(DocumentAccessError, match="unsupported object type 'sheet'"):
            svc.resolve_doc("https://example.feishu.cn/wiki/wikcnSheet999")

    def test_read_doc_truncation_and_get_outline(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)
        content = svc.read_doc("diary")
        assert content.document_id == "doxcnDiary123"
        assert content.title == "2026 日记"
        assert content.revision_id == 1
        assert "# 12月17日" in content.markdown
        assert "今天开始搭建飞书 Agent。" in content.markdown
        assert len(content.blocks) == 3  # page + h1 + p1

        # Truncation when content exceeds max_chars
        fake_feishu_client.seed_document(
            "doxcnLong1",
            title="Long Doc",
            blocks=[
                {
                    "block_id": f"b_{i}",
                    "block_type": 2,
                    "text": {"elements": [{"text_run": {"content": f"Paragraph {i}: " + "x" * 40}}]},
                }
                for i in range(10)
            ],
        )
        truncated = svc.read_doc("doxcnLong1", max_chars=120)
        assert len(truncated.markdown) <= 120
        assert truncated.markdown.endswith("...[truncated]")
        assert len(truncated.raw_text) <= 120

        outline = svc.get_outline("diary")
        assert outline["document_id"] == "doxcnDiary123"
        assert outline["total_blocks"] == 3
        assert len(outline["headings"]) == 1
        assert outline["headings"][0]["block_id"] == "blk_h1"
        assert outline["headings"][0]["text"] == "12月17日"

    def test_restrict_writes_to_configured_enforced(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        fake_feishu_client.seed_document(
            "doxcnExternal999",
            title="External Doc",
            blocks=[
                {
                    "block_id": "blk_ext1",
                    "block_type": 2,
                    "text": {"elements": [{"text_run": {"content": "External text"}}]},
                }
            ],
        )
        restricted_settings = test_settings.model_copy(
            update={
                "docs": test_settings.docs.model_copy(
                    update={"restrict_writes_to_configured": True}
                )
            }
        )
        svc = FeishuDocService(fake_feishu_client, restricted_settings)

        # Reads remain allowed on unconfigured documents
        assert svc.read_doc("doxcnExternal999").title == "External Doc"

        # Writes on configured alias AND configured doc URL/id succeed
        assert svc.append_markdown("diary", "Configured append")["created_count"] == 1
        assert svc.append_markdown("weekly", "Configured wiki append")["created_count"] == 1
        assert (
            svc.append_markdown("https://example.feishu.cn/docx/doxcnDiary123", "By URL")[
                "created_count"
            ]
            == 1
        )

        # All write/prepare/execute paths on unconfigured doc raise AuthorizationError
        img_file = tmp_path / "shot.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n1234")

        with pytest.raises(AuthorizationError):
            svc.append_markdown("doxcnExternal999", "Should fail")
        with pytest.raises(AuthorizationError):
            svc.upload_image_to_doc("doxcnExternal999", str(img_file))
        with pytest.raises(AuthorizationError):
            svc.prepare_replace_block("doxcnExternal999", "blk_ext1", "New text")
        with pytest.raises(AuthorizationError):
            svc.prepare_delete_blocks("doxcnExternal999", ["blk_ext1"])

        unrestricted_svc = FeishuDocService(fake_feishu_client, test_settings)
        prepared = unrestricted_svc.prepare_replace_block("doxcnExternal999", "blk_ext1", "New text")
        with pytest.raises(AuthorizationError):
            svc.execute_approved_action(_make_approval(prepared))

    def test_append_markdown_root_and_after_block_id(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        # Append to root
        res_root = svc.append_markdown("diary", "## 小结\n\n完成第一版。")
        assert res_root["index"] == -1
        assert res_root["created_count"] == 2
        assert len(res_root["created_block_ids"]) == 2

        # Insert right after blk_h1 (index 0 -> insert at index 1, before blk_p1)
        res_after = svc.append_markdown("diary", "紧跟标题的说明。", after_block_id="blk_h1")
        assert res_after["parent_block_id"] == "doxcnDiary123"
        assert res_after["index"] == 1
        inserted_id = res_after["created_block_ids"][0]

        root_blk = next(
            b for b in fake_feishu_client.list_document_blocks("doxcnDiary123") if b["block_type"] == 1
        )
        assert root_blk["children"][0] == "blk_h1"
        assert root_blk["children"][1] == inserted_id
        assert root_blk["children"][2] == "blk_p1"

        # Invalid anchor cases
        with pytest.raises(DocumentAccessError):
            svc.append_markdown("diary", "x", after_block_id="blk_missing")
        with pytest.raises(DocumentAccessError):
            svc.append_markdown("diary", "x", after_block_id="doxcnDiary123")
        with pytest.raises(DocumentAccessError):
            svc.append_markdown("diary", "   ")

    def test_upload_image_to_doc_and_validation(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        img = tmp_path / "chart.png"
        img_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
        img.write_bytes(img_bytes)

        result = svc.upload_image_to_doc("diary", str(img), caption="图 1：**性能曲线**")
        assert result["status"] == "ok"
        assert result["file_name"] == "chart.png"
        assert result["size_bytes"] == len(img_bytes)
        assert result["caption_block_id"] is not None

        assert len(fake_feishu_client.uploaded_media) == 1
        uploaded = fake_feishu_client.uploaded_media[0]
        assert uploaded["image_block_id"] == result["image_block_id"]
        assert uploaded["file_token"] == result["file_token"]

        blocks = fake_feishu_client.list_document_blocks("doxcnDiary123")
        img_blk = next(b for b in blocks if b["block_id"] == result["image_block_id"])
        assert img_blk["block_type"] == 27
        assert img_blk["image"]["token"] == result["file_token"]

        # Validation failures: missing, empty, oversized (>20MB)
        with pytest.raises(DocumentAccessError, match="not found"):
            svc.upload_image_to_doc("diary", str(tmp_path / "does_not_exist.png"))

        empty_img = tmp_path / "empty.png"
        empty_img.write_bytes(b"")
        with pytest.raises(DocumentAccessError, match="empty"):
            svc.upload_image_to_doc("diary", str(empty_img))

        orig_stat = Path.stat

        def fake_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
            st = orig_stat(self, *args, **kwargs)
            if self == img:
                return SimpleNamespace(st_mode=st.st_mode, st_size=MAX_IMAGE_SIZE_BYTES + 1)
            return st

        monkeypatch.setattr(Path, "stat", fake_stat)
        with pytest.raises(DocumentAccessError, match="20MB"):
            svc.upload_image_to_doc("diary", str(img))

    def test_prepare_and_execute_replace_block_with_stale_protection(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        # Prepare must NOT mutate document
        before_rev = fake_feishu_client.get_document_meta("doxcnDiary123")["revision_id"]
        prepared = svc.prepare_replace_block("diary", "blk_p1", "今天完成了 **飞书 Agent** 核心开发。")
        assert fake_feishu_client.get_document_meta("doxcnDiary123")["revision_id"] == before_rev
        assert prepared["action_type"] == "replace_block"
        assert prepared["document_id"] == "doxcnDiary123"
        assert prepared["doc_label"] == "diary (2026 日记)"
        assert prepared["preview_before"] == "今天开始搭建飞书 Agent。"
        assert prepared["preview_after"] == "今天完成了 **飞书 Agent** 核心开发。"

        # Execute approved replacement
        exec_result = svc.execute_approved_action(_make_approval(prepared))
        assert exec_result["status"] == "executed"
        assert "今天完成了 **飞书 Agent** 核心开发。" in svc.read_doc("diary").markdown

        # Re-executing the same stale approval MUST fail safely because text changed
        with pytest.raises(DocumentAccessError, match="Stale approval"):
            svc.execute_approved_action(_make_approval(prepared))

        # Non-editable block (divider or root page) rejected at prepare time
        div_res = svc.append_markdown("diary", "---")
        div_id = div_res["created_block_ids"][0]
        with pytest.raises(DocumentAccessError, match="not text-editable"):
            svc.prepare_replace_block("diary", div_id, "text")
        with pytest.raises(DocumentAccessError, match="not text-editable"):
            svc.prepare_replace_block("diary", "doxcnDiary123", "text")

    def test_prepare_and_execute_delete_blocks_multirange_and_stale_protection(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        fake_feishu_client.seed_document(
            "doxcnDel1",
            title="Delete Test",
            blocks=[
                {"block_id": f"b{i}", "block_type": 2, "text": {"elements": [{"text_run": {"content": f"Line {i}"}}]}}
                for i in range(5)
            ],
        )
        svc = FeishuDocService(fake_feishu_client, test_settings)

        # Refuses deleting root page block
        with pytest.raises(DocumentAccessError, match="root page block"):
            svc.prepare_delete_blocks("doxcnDel1", ["doxcnDel1"])

        # Select non-contiguous + contiguous blocks: b0, b1, b3, b4 (keeping only b2!)
        prepared = svc.prepare_delete_blocks("doxcnDel1", ["b0", "b3", "b1", "b4"])
        assert prepared["action_type"] == "delete_blocks"
        assert len(fake_feishu_client.list_document_blocks("doxcnDel1")) == 6  # not mutated yet

        # Insert an unrelated block at the VERY BEGINNING before execution to shift all indices by +1!
        fake_feishu_client.create_block_children(
            "doxcnDel1",
            "doxcnDel1",
            [{"block_type": 2, "text": {"elements": [{"text_run": {"content": "Prepended"}}]}}],
            index=0,
        )

        # Execute should dynamically re-resolve indices ([1, 2] and [4, 5]) and delete descending!
        result = svc.execute_approved_action(_make_approval(prepared))
        assert result["status"] == "executed"
        assert result["deleted_count"] == 4
        assert [(r["start_index"], r["end_index"]) for r in result["deleted_ranges"]] == [
            (4, 6),
            (1, 3),
        ]

        assert svc.read_doc("doxcnDel1").markdown == "Prepended\n\nLine 2"
        blocks_after = fake_feishu_client.list_document_blocks("doxcnDel1")
        root_after = next(b for b in blocks_after if b["block_type"] == 1)
        by_id_after = {b["block_id"]: b for b in blocks_after}
        ordered_texts = [
            by_id_after[cid]["text"]["elements"][0]["text_run"]["content"]
            for cid in root_after["children"]
        ]
        assert ordered_texts == ["Prepended", "Line 2"]

    def test_replace_code_block_and_nested_delete_blocks(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        fake_feishu_client.seed_document(
            "doxcnCodeNested",
            title="Code & Nested",
            blocks=[
                {
                    "block_id": "blk_code",
                    "block_type": 14,
                    "code": {
                        "elements": [{"text_run": {"content": "x = 1"}}],
                        "style": {"language": CODE_LANGUAGE_MAP["python"]},
                    },
                },
                {
                    "block_id": "blk_parent_b",
                    "block_type": 12,
                    "bullet": {"elements": [{"text_run": {"content": "Parent item"}}]},
                    "children": ["blk_child_b"],
                },
                {
                    "block_id": "blk_child_b",
                    "parent_id": "blk_parent_b",
                    "block_type": 12,
                    "bullet": {"elements": [{"text_run": {"content": "Child item"}}]},
                    "children": [],
                },
            ],
        )
        # Fix root children list so blk_child_b is only under blk_parent_b
        root_blk = fake_feishu_client.blocks["doxcnCodeNested"][0]
        root_blk["children"] = ["blk_code", "blk_parent_b"]

        svc = FeishuDocService(fake_feishu_client, test_settings)

        # Replace code block with fenced markdown -> strips outer fence cleanly
        prep_code = svc.prepare_replace_block(
            "doxcnCodeNested", "blk_code", "```python\nx = 42\nprint(x)\n```"
        )
        assert prep_code["payload"]["elements"] == [{"text_run": {"content": "x = 42\nprint(x)"}}]
        svc.execute_approved_action(_make_approval(prep_code))
        assert "x = 42\nprint(x)" in svc.read_doc("doxcnCodeNested").markdown

        # Delete both parent and child together -> deletes parent once without error
        prep_del = svc.prepare_delete_blocks("doxcnCodeNested", ["blk_parent_b", "blk_child_b"])
        del_res = svc.execute_approved_action(_make_approval(prep_del))
        assert del_res["status"] == "executed"
        assert len(del_res["deleted_ranges"]) == 1
        assert del_res["deleted_ranges"][0]["parent_block_id"] == "doxcnCodeNested"

    def test_delete_blocks_fails_closed_when_one_target_is_stale(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        fake_feishu_client.seed_document(
            "doxcnStale1",
            title="Stale Delete Test",
            blocks=[
                {"block_id": "s0", "block_type": 2, "text": {"elements": [{"text_run": {"content": "Keep if fails"}}]}},
                {"block_id": "s1", "block_type": 2, "text": {"elements": [{"text_run": {"content": "Will change"}}]}},
            ],
        )
        svc = FeishuDocService(fake_feishu_client, test_settings)
        prepared = svc.prepare_delete_blocks("doxcnStale1", ["s0", "s1"])

        # Modify s1 concurrently before approval execution
        fake_feishu_client.update_block_text(
            "doxcnStale1", "s1", [{"text_run": {"content": "Modified concurrently"}}]
        )

        with pytest.raises(DocumentAccessError, match="Stale approval"):
            svc.execute_approved_action(_make_approval(prepared))

        # Neither s0 nor s1 should have been deleted (fail-closed!)
        remaining_ids = {b["block_id"] for b in fake_feishu_client.list_document_blocks("doxcnStale1")}
        assert {"s0", "s1"}.issubset(remaining_ids)


# ======================================================================
# 3. MediaManager Downloads & Path Sanitization
# ======================================================================
class TestMediaManager:
    def test_sanitize_filename_and_turn_id(self) -> None:
        assert sanitize_filename("../../etc/passwd", fallback="f.bin") == "passwd"
        assert sanitize_filename(r"..\..\Windows\System32\cmd.exe", fallback="f.bin") == "cmd.exe"
        assert sanitize_filename(".env", fallback="f.bin") == "env"
        assert sanitize_filename("...", fallback="f.bin") == "f.bin"
        assert sanitize_filename("bad\x00name:test?.pdf", fallback="f.bin") == "badname_test_.pdf"
        assert sanitize_filename("2026年周报.pdf", fallback="f.bin") == "2026年周报.pdf"
        assert sanitize_path_segment("../../../escape") == "escape"
        assert sanitize_path_segment("...") == "turn"

    def test_download_image_file_and_post_messages(
        self,
        fake_feishu_client: FakeFeishuClient,
        tmp_path: Path,
    ) -> None:
        media_dir = tmp_path / "media"
        mgr = MediaManager(fake_feishu_client, media_dir)

        png_bytes = b"\x89PNG\r\n\x1a\nPNGDATA"
        jpg_bytes = b"\xff\xd8\xff\xe0JPGDATA"
        pdf_bytes = b"%PDF-1.4 sample"

        fake_feishu_client.resources[("om_img1", "img_v2_1", "image")] = png_bytes
        fake_feishu_client.resources[("om_file1", "file_v2_1", "file")] = pdf_bytes
        fake_feishu_client.resources[("om_post1", "img_p1", "image")] = png_bytes
        fake_feishu_client.resources[("om_post1", "img_p2", "image")] = jpg_bytes

        # 1. Image message
        img_msg = IncomingMessage(
            event_id="ev_1",
            message_id="om_img1",
            chat_id="oc_1",
            chat_type="p2p",
            sender_open_id="ou_1",
            msg_type="image",
            raw_content={"image_key": "img_v2_1"},
        )
        img_refs = mgr.download_incoming_attachments(img_msg, "turn_001")
        assert len(img_refs) == 1
        assert img_refs[0].kind == "image"
        assert img_refs[0].mime_type == "image/png"
        assert img_refs[0].file_name == "img_v2_1.png"
        assert Path(img_refs[0].local_path).read_bytes() == png_bytes

        # 2. File message with path traversal filename & turn_id
        file_msg = IncomingMessage(
            event_id="ev_2",
            message_id="om_file1",
            chat_id="oc_1",
            chat_type="p2p",
            sender_open_id="ou_1",
            msg_type="file",
            raw_content={"file_key": "file_v2_1", "file_name": "../../../etc/../../周报.pdf"},
        )
        file_refs = mgr.download_incoming_attachments(file_msg, "../../bad_turn")
        assert len(file_refs) == 1
        saved_path = Path(file_refs[0].local_path).resolve()
        assert saved_path.is_relative_to(media_dir.resolve())
        assert saved_path.name == "周报.pdf"
        assert saved_path.read_bytes() == pdf_bytes
        assert file_refs[0].mime_type == "application/pdf"

        # 3. Post message (localized rich text with embedded img tags, including duplicate key)
        post_msg = IncomingMessage(
            event_id="ev_3",
            message_id="om_post1",
            chat_id="oc_1",
            chat_type="group",
            sender_open_id="ou_1",
            msg_type="post",
            raw_content={
                "zh_cn": {
                    "title": "截图反馈",
                    "content": [
                        [{"tag": "text", "text": "看图："}, {"tag": "img", "image_key": "img_p1"}],
                        [{"tag": "img", "image_key": "img_p2"}, {"tag": "img", "image_key": "img_p1"}],
                    ],
                }
            },
        )
        post_refs = mgr.download_incoming_attachments(post_msg, "turn_post")
        assert [r.file_key for r in post_refs] == ["img_p1", "img_p2"]
        assert [r.mime_type for r in post_refs] == ["image/png", "image/jpeg"]
        assert all(Path(r.local_path).is_file() for r in post_refs)

        # 4. Direct (non-localized) post message with webp image + duplicate filename collision
        webp_bytes = b"RIFF\x12\x00\x00\x00WEBPVP8 "
        fake_feishu_client.resources[("om_direct_post", "img_w1", "image")] = webp_bytes
        direct_post = IncomingMessage(
            event_id="ev_3b",
            message_id="om_direct_post",
            chat_id="oc_1",
            chat_type="p2p",
            sender_open_id="ou_1",
            msg_type="post",
            raw_content={"title": "Direct", "content": [[{"tag": "img", "image_key": "img_w1"}]]},
        )
        direct_refs = mgr.download_incoming_attachments(direct_post, "turn_collision")
        assert len(direct_refs) == 1
        assert direct_refs[0].file_name == "img_w1.webp"
        assert direct_refs[0].mime_type == "image/webp"

        # Downloading the same filename again in the same turn produces a collision-free suffix
        direct_refs_2 = mgr.download_incoming_attachments(direct_post, "turn_collision")
        assert direct_refs_2[0].file_name == "img_w1_1.webp"

        # 5. Plain text message produces no attachments and no directory
        txt_msg = IncomingMessage(
            event_id="ev_4",
            message_id="om_txt1",
            chat_id="oc_1",
            chat_type="p2p",
            sender_open_id="ou_1",
            msg_type="text",
            text="hello",
        )
        assert mgr.download_incoming_attachments(txt_msg, "turn_empty") == []
        assert not (media_dir / "turn_empty").exists()


# ======================================================================
# 4. LarkFeishuClient Construction, Pagination, Batching & Error Wrapping
# ======================================================================
class TestLarkFeishuClient:
    def test_client_domain_construction_and_logger_stderr(
        self,
        test_settings: Settings,
    ) -> None:
        feishu_client = LarkFeishuClient(test_settings)
        assert isinstance(feishu_client, FeishuClientProtocol)
        assert feishu_client._client._config.domain == lark.FEISHU_DOMAIN

        lark_settings = test_settings.model_copy(
            update={"feishu": test_settings.feishu.model_copy(update={"domain": "lark"})}
        )
        lark_client = LarkFeishuClient(lark_settings)
        assert lark_client._client._config.domain == lark.LARK_DOMAIN

        # Ensure lark-oapi's "Lark" logger never points at sys.stdout
        lark_logger = logging.getLogger("Lark")
        for handler in lark_logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                assert handler.stream is not sys.stdout

        # Missing secrets raises ConfigError
        bad_settings = test_settings.model_copy(
            update={"secrets": test_settings.secrets.model_copy(update={"app_id": "", "app_secret": ""})}
        )
        with pytest.raises(ConfigError):
            LarkFeishuClient(bad_settings)

    def test_im_wiki_docx_media_and_verify_credentials_mocked_sdk(
        self,
        test_settings: Settings,
    ) -> None:
        sdk = MagicMock()
        client = LarkFeishuClient(test_settings, sdk_client=sdk)

        # send_text_message (create vs reply)
        sdk.im.v1.message.create.return_value = _mock_sdk_response(
            data=SimpleNamespace(message_id="om_created_1")
        )
        sdk.im.v1.message.reply.return_value = _mock_sdk_response(
            data=SimpleNamespace(message_id="om_replied_1")
        )
        assert client.send_text_message("oc_1", "hello") == "om_created_1"
        create_req = sdk.im.v1.message.create.call_args.args[0]
        assert create_req.receive_id_type == "chat_id"
        assert create_req.request_body.msg_type == "text"
        assert json.loads(create_req.request_body.content) == {"text": "hello"}

        assert client.send_card_message("oc_1", {"schema": "2.0"}, reply_to_message_id="om_orig") == "om_replied_1"
        reply_req = sdk.im.v1.message.reply.call_args.args[0]
        assert reply_req.message_id == "om_orig"
        assert reply_req.request_body.msg_type == "interactive"

        # update_card_message
        sdk.im.v1.message.patch.return_value = _mock_sdk_response()
        client.update_card_message("om_card_1", {"schema": "2.0"})
        patch_req = sdk.im.v1.message.patch.call_args.args[0]
        assert patch_req.message_id == "om_card_1"

        # delete_message (recall bot message; blank message_id is a no-op)
        sdk.im.v1.message.delete.return_value = _mock_sdk_response()
        client.delete_message("   ")
        sdk.im.v1.message.delete.assert_not_called()
        client.delete_message("om_card_1")
        del_req = sdk.im.v1.message.delete.call_args.args[0]
        assert del_req.message_id == "om_card_1"

        # upload_im_image & send_image_message (direct and in-thread reply)
        sdk.im.v1.image.create.return_value = _mock_sdk_response(
            data=SimpleNamespace(image_key="img_v3_mock_1")
        )
        assert client.upload_im_image(b"\x89PNG\r\n\x1a\nfake") == "img_v3_mock_1"
        img_create_req = sdk.im.v1.image.create.call_args.args[0]
        assert img_create_req.request_body.image_type == "message"

        with pytest.raises(FeishuAPIError, match="empty"):
            client.upload_im_image(b"")

        assert client.send_image_message("oc_1", "img_v3_mock_1") == "om_created_1"
        img_msg_req = sdk.im.v1.message.create.call_args.args[0]
        assert img_msg_req.request_body.msg_type == "image"
        assert json.loads(img_msg_req.request_body.content) == {"image_key": "img_v3_mock_1"}

        assert (
            client.send_image_message(
                "oc_1",
                "img_v3_mock_1",
                reply_to_message_id="om_root",
                reply_in_thread=True,
            )
            == "om_replied_1"
        )
        img_reply_req = sdk.im.v1.message.reply.call_args.args[0]
        assert img_reply_req.message_id == "om_root"
        assert img_reply_req.request_body.msg_type == "image"
        assert img_reply_req.request_body.reply_in_thread is True

        # download_message_resource
        sdk.im.v1.message_resource.get.return_value = _mock_sdk_response(file_bytes=b"imgdata")
        assert client.download_message_resource("om_1", "img_k1", "image") == b"imgdata"

        # resolve_wiki_node
        sdk.wiki.v2.space.get_node.return_value = _mock_sdk_response(
            data=SimpleNamespace(node={"node_token": "wik1", "obj_token": "dox1", "obj_type": "docx"})
        )
        assert client.resolve_wiki_node("wik1")["obj_token"] == "dox1"

        # get_document_meta & raw_content
        sdk.docx.v1.document.get.return_value = _mock_sdk_response(
            data=SimpleNamespace(document={"document_id": "dox1", "title": "T", "revision_id": 3})
        )
        assert client.get_document_meta("dox1")["revision_id"] == 3
        sdk.docx.v1.document.raw_content.return_value = _mock_sdk_response(
            data=SimpleNamespace(content="raw text")
        )
        assert client.get_document_raw_content("dox1") == "raw text"

        # list_document_blocks with pagination
        sdk.docx.v1.document_block.list.side_effect = [
            _mock_sdk_response(
                data=SimpleNamespace(items=[{"block_id": "b1"}], has_more=True, page_token="tok_2")
            ),
            _mock_sdk_response(
                data=SimpleNamespace(items=[{"block_id": "b2"}], has_more=False, page_token=None)
            ),
        ]
        blocks = client.list_document_blocks("dox1")
        assert [b["block_id"] for b in blocks] == ["b1", "b2"]
        assert sdk.docx.v1.document_block.list.call_count == 2
        assert sdk.docx.v1.document_block.list.call_args_list[1].args[0].page_token == "tok_2"

        # create_block_children batching (>50 blocks -> 3 requests) with advancing index!
        children_120 = [
            {"block_type": 2, "text": {"elements": [{"text_run": {"content": f"p{i}"}}]}}
            for i in range(120)
        ]
        sdk.docx.v1.document_block_children.create.side_effect = [
            _mock_sdk_response(data=SimpleNamespace(children=[{"block_id": f"c{i}"} for i in range(50)])),
            _mock_sdk_response(data=SimpleNamespace(children=[{"block_id": f"c{i}"} for i in range(50, 100)])),
            _mock_sdk_response(data=SimpleNamespace(children=[{"block_id": f"c{i}"} for i in range(100, 120)])),
        ]
        created = client.create_block_children("dox1", "dox1", children_120, index=5)
        assert len(created) == 120
        assert sdk.docx.v1.document_block_children.create.call_count == 3
        req_indices = [
            call.args[0].request_body.index
            for call in sdk.docx.v1.document_block_children.create.call_args_list
        ]
        req_sizes = [
            len(call.args[0].request_body.children)
            for call in sdk.docx.v1.document_block_children.create.call_args_list
        ]
        assert req_indices == [5, 55, 105]
        assert req_sizes == [50, 50, 20]

        # create_block_children batching with default index=-1 keeps index=-1 for every batch
        sdk.docx.v1.document_block_children.create.reset_mock()
        sdk.docx.v1.document_block_children.create.side_effect = [
            _mock_sdk_response(data=SimpleNamespace(children=[{"block_id": f"a{i}"} for i in range(50)])),
            _mock_sdk_response(data=SimpleNamespace(children=[{"block_id": f"a{i}"} for i in range(50, 60)])),
        ]
        created_append = client.create_block_children("dox1", "dox1", children_120[:60], index=-1)
        assert len(created_append) == 60
        assert [
            call.args[0].request_body.index
            for call in sdk.docx.v1.document_block_children.create.call_args_list
        ] == [-1, -1]

        # update_block_text & replace_image_block & delete_block_children
        sdk.docx.v1.document_block.patch.return_value = _mock_sdk_response(
            data=SimpleNamespace(block={"block_id": "b1"})
        )
        assert client.update_block_text("dox1", "b1", [{"text_run": {"content": "hi"}}]) == {"block_id": "b1"}
        assert client.replace_image_block("dox1", "img_blk", "ftok_1") == {"block_id": "b1"}

        sdk.docx.v1.document_block_children.batch_delete.return_value = _mock_sdk_response()
        client.delete_block_children("dox1", "dox1", 1, 3)
        del_req = sdk.docx.v1.document_block_children.batch_delete.call_args.args[0]
        assert (del_req.request_body.start_index, del_req.request_body.end_index) == (1, 3)

        # upload_media_for_docx_image
        sdk.drive.v1.media.upload_all.return_value = _mock_sdk_response(
            data=SimpleNamespace(file_token="ftok_media_1")
        )
        assert client.upload_media_for_docx_image("img_blk", "a.png", b"12345") == "ftok_media_1"
        up_req = sdk.drive.v1.media.upload_all.call_args.args[0]
        assert up_req.request_body.parent_type == "docx_image"
        assert up_req.request_body.parent_node == "img_blk"
        assert up_req.request_body.size == 5

        # verify_credentials (handles raw top-level JSON expire, never leaks token)
        sdk.auth.v3.tenant_access_token.internal.return_value = _mock_sdk_response(
            data=None,
            raw_content=json.dumps(
                {"code": 0, "msg": "ok", "tenant_access_token": "t-secret", "expire": 7200}
            ).encode("utf-8"),
        )
        verified = client.verify_credentials()
        assert verified == {"ok": True, "domain": "feishu", "expire": 7200}
        assert "t-secret" not in str(verified)

    def test_error_wrapping_preserves_code_and_log_id(
        self,
        test_settings: Settings,
    ) -> None:
        sdk = MagicMock()
        client = LarkFeishuClient(test_settings, sdk_client=sdk)

        sdk.docx.v1.document.get.return_value = _mock_sdk_response(
            success=False,
            code=1770002,
            msg="not found",
            log_id="20261217logid",
        )
        with pytest.raises(FeishuAPIError) as exc_info:
            client.get_document_meta("dox_missing")
        assert exc_info.value.code == 1770002
        assert exc_info.value.log_id == "20261217logid"
        assert "1770002" in str(exc_info.value)
        assert "20261217logid" in str(exc_info.value)

        # Unexpected transport exception wrapped cleanly as FeishuAPIError
        sdk.auth.v3.tenant_access_token.internal.side_effect = RuntimeError("connection reset")
        with pytest.raises(FeishuAPIError, match="connection reset"):
            client.verify_credentials()

    def test_docs_service_send_image_to_chat_and_size_guard(
        self,
        test_settings: Settings,
        fake_feishu_client: Any,
        tmp_path: Path,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        img = tmp_path / "curve.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

        res = svc.send_image_to_chat(
            "oc_group_1",
            str(img),
            caption="Training loss curve",
            reply_to_message_id="om_root_1",
            reply_in_thread=True,
        )
        assert res["status"] == "ok"
        assert res["chat_id"] == "oc_group_1"
        assert res["reply_in_thread"] is True
        assert res["caption_message_id"] is not None
        assert len(fake_feishu_client.uploaded_media) == 1
        assert fake_feishu_client.uploaded_media[0]["kind"] == "im_image"
        assert len(fake_feishu_client.sent_messages) == 2
        assert fake_feishu_client.sent_messages[0]["kind"] == "image"
        assert fake_feishu_client.sent_messages[0]["reply_to_message_id"] == "om_root_1"
        assert fake_feishu_client.sent_messages[0]["reply_in_thread"] is True
        assert fake_feishu_client.sent_messages[1]["kind"] == "text"
        assert fake_feishu_client.sent_messages[1]["text"] == "Training loss curve"

        # Empty file rejected
        empty_img = tmp_path / "empty.png"
        empty_img.write_bytes(b"")
        with pytest.raises(DocumentAccessError, match="empty"):
            svc.send_image_to_chat("oc_group_1", str(empty_img))

        # >10MB file rejected
        big_img = tmp_path / "huge.png"
        big_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * (10 * 1024 * 1024 + 1))
        with pytest.raises(DocumentAccessError, match="10MB"):
            svc.send_image_to_chat("oc_group_1", str(big_img))


# ======================================================================
# 5. Markdown Pipe Table -> Feishu Native Table (block_type=31)
# ======================================================================
class TestMarkdownTableToNativeDocx:
    def test_parse_gfm_table_alignments_inline_escapes_br_and_ragged_rows(self) -> None:
        md = (
            "| 模型 | 延迟 (`a | b`) | 备注 |\n"
            "| :--- | :---: | ---: |\n"
            "| **StridedCNN** | `0.80 ms` | line1<br>line2 with `<br>` |\n"
            "| A \\| B |  |\n"
            "| Extra | 1 | 2 | ignored |\n"
        )
        blocks = markdown_to_docx_blocks(md)
        assert len(blocks) == 1
        tbl = blocks[0]
        assert tbl["block_type"] == 31
        prop = tbl["table"]["property"]
        assert prop["row_size"] == 4
        assert prop["column_size"] == 3
        assert prop["header_row"] is True
        assert len(prop["column_width"]) == 3
        assert all(isinstance(w, int) and w >= 80 for w in prop["column_width"])
        assert tbl["table_alignments"] == [
            TABLE_ALIGN_LEFT,
            TABLE_ALIGN_CENTER,
            TABLE_ALIGN_RIGHT,
        ]

        rows = tbl["table_rows"]
        assert len(rows) == 4
        # Header cell 1 preserves pipe inside inline code span
        h1_elems = rows[0][1][0]["text"]["elements"]
        assert any(
            e["text_run"]["content"] == "a | b"
            and e["text_run"].get("text_element_style", {}).get("inline_code") is True
            for e in h1_elems
        )
        # Center & right alignment applied on cell text styles, left omitted
        assert "style" not in rows[0][0][0]["text"]
        assert rows[0][1][0]["text"]["style"] == {"align": TABLE_ALIGN_CENTER}
        assert rows[0][2][0]["text"]["style"] == {"align": TABLE_ALIGN_RIGHT}

        # Row 1 col 0 bold, col 2 split into 2 paragraphs on `<br>` while `<br>` inside backticks kept
        assert rows[1][0][0]["text"]["elements"][0]["text_run"] == {
            "content": "StridedCNN",
            "text_element_style": {"bold": True},
        }
        assert len(rows[1][2]) == 2
        assert rows[1][2][0]["text"]["elements"][0]["text_run"]["content"] == "line1"
        r1c2_p2 = "".join(e["text_run"]["content"] for e in rows[1][2][1]["text"]["elements"])
        assert r1c2_p2 == "line2 with <br>"

        # Row 2: escaped `\|` -> literal `|`, empty middle cell, short row padded with empty col 2
        assert rows[2][0][0]["text"]["elements"][0]["text_run"]["content"] == "A | B"
        assert rows[2][1][0]["text"]["elements"] == [{"text_run": {"content": ""}}]
        assert rows[2][2][0]["text"]["elements"] == [{"text_run": {"content": ""}}]

        # Row 3: excess column truncated to col_size=3
        assert len(rows[3]) == 3
        assert rows[3][2][0]["text"]["elements"][0]["text_run"]["content"] == "2"

        # Pre-upload direct round-trip & block summary
        rendered = docx_blocks_to_markdown(blocks)
        assert "| 模型 | 延迟 (`a \\| b`) | 备注 |" in rendered
        assert "| **StridedCNN** | `0.80 ms` | line1<br>line2 with `<br>` |" in rendered
        assert "| A \\| B |  |  |" in rendered
        summaries = summarize_blocks(blocks)
        assert summaries[0].block_type == 31
        assert summaries[0].text == "[table:4x3]"

    def test_table_variants_and_non_tables_stay_paragraphs(self) -> None:
        # Table without outer pipes + paragraph immediately before table (no blank line)
        md = (
            "Summary line:\n"
            "Name | Value\n"
            "--- | ---:\n"
            "alpha | 10\n\n"
            "Header only:\n"
            "| OnlyCol |\n"
            "| --- |\n\n"
            "Not a table | just pipes\n"
            "Still paragraph | no delimiter\n\n"
            "Pipe before HR | foo\n"
            "---\n\n"
            "Mismatch | cols\n"
            "| --- | --- | --- |\n"
        )
        blocks = markdown_to_docx_blocks(md)
        types = [b["block_type"] for b in blocks]
        assert types == [
            2,   # "Summary line:"
            31,  # 2x2 table without outer pipes
            2,   # "Header only:"
            31,  # 1x1 header-only table
            2,   # "Not a table | just pipes\nStill paragraph | no delimiter"
            2,   # "Pipe before HR | foo"
            22,  # "---" divider
            2,   # "Mismatch | cols\n| --- | --- | --- |"
        ]
        assert blocks[1]["table"]["property"]["row_size"] == 2
        assert blocks[1]["table"]["property"]["column_size"] == 2
        assert blocks[3]["table"]["property"]["row_size"] == 1
        assert blocks[3]["table"]["property"]["column_size"] == 1

    def test_build_table_descendant_payloads_schema_and_large_table_chunking(self) -> None:
        md = (
            "| K | V |\n"
            "| --- | ---: |\n"
            + "".join(f"| row_{i} | {i} |\n" for i in range(10))
        )
        tbl = markdown_to_docx_blocks(md)[0]

        # Normal size -> 1 single descendant payload
        payloads = build_table_descendant_payloads(tbl, id_prefix="tbl_0")
        assert len(payloads) == 1
        children_id, descendants = payloads[0]
        assert children_id == ["tbl_0_0"]
        # 1 table + 22 cells + 22 text blocks = 45 blocks
        assert len(descendants) == 1 + 11 * 2 * 2
        root_tbl = descendants[0]
        assert root_tbl["block_type"] == 31
        assert "merge_info" not in root_tbl["table"]["property"]
        assert "cells" not in root_tbl["table"]
        assert len(root_tbl["children"]) == 22

        # Every table_cell has table_cell={} and >=1 child
        cells = [b for b in descendants if b["block_type"] == 32]
        assert len(cells) == 22
        assert all(c["table_cell"] == {} and len(c["children"]) >= 1 for c in cells)

        # Tight max_blocks budget triggers automatic row chunking repeating header row
        chunked = build_table_descendant_payloads(tbl, id_prefix="big", max_blocks=17)
        # Cost per 2-col row = 4 blocks; header = 4 + table = 1 -> 5; max 3 body rows (5+12=17) per chunk
        # 10 body rows -> 4 chunks: 3 + 3 + 3 + 1 body rows (+1 header row each)
        assert len(chunked) == 4
        body_rows_seen: list[str] = []
        for cid_list, desc in chunked:
            assert len(cid_list) == 1
            assert len(desc) <= 17
            chunk_tbl = desc[0]
            assert chunk_tbl["table"]["property"]["header_row"] is True
            by_id = {b["block_id"]: b for b in desc}
            # First cell of every chunk must repeat header "K"
            first_cell_id = chunk_tbl["children"][0]
            first_text_id = by_id[first_cell_id]["children"][0]
            assert by_id[first_text_id]["text"]["elements"][0]["text_run"]["content"] == "K"
            # Collect body row first-column values
            r_size = chunk_tbl["table"]["property"]["row_size"]
            for r in range(1, r_size):
                cid = chunk_tbl["children"][r * 2]
                tid = by_id[cid]["children"][0]
                body_rows_seen.append(by_id[tid]["text"]["elements"][0]["text_run"]["content"])
        assert body_rows_seen == [f"row_{i}" for i in range(10)]

    def test_append_markdown_interleaved_tables_and_after_block_id_ordering(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)

        md = (
            "## 实验对比\n\n"
            "首段说明。\n\n"
            "| 策略 | 成功率 | 耗时 |\n"
            "| :--- | :---: | ---: |\n"
            "| Baseline | 85% | `1.2ms` |\n"
            "| **Ours** | **96%** | `0.8ms` |\n\n"
            "- 结论 1\n\n"
            "| 节点 | GPU |\n"
            "| --- | --- |\n"
            "| gpu-node-a | GPU 0 |\n\n"
            "尾段总结。"
        )
        # Insert directly after blk_h1 (before existing blk_p1)
        res = svc.append_markdown("diary", md, after_block_id="blk_h1")
        assert res["status"] == "ok"
        assert res["index"] == 1
        # 6 top-level blocks: h2, para, table1, bullet, table2, para
        assert res["created_count"] == 6
        assert len(res["created_block_ids"]) == 6

        raw_blocks = fake_feishu_client.list_document_blocks("doxcnDiary123")
        by_id = {b["block_id"]: b for b in raw_blocks}
        root_children = by_id["doxcnDiary123"]["children"]
        # Existing blk_h1 at 0, 6 inserted blocks at 1..6, existing blk_p1 pushed to 7!
        assert root_children[0] == "blk_h1"
        assert root_children[1:7] == res["created_block_ids"]
        assert root_children[7] == "blk_p1"
        assert [by_id[cid]["block_type"] for cid in root_children] == [
            3,   # blk_h1
            4,   # ## 实验对比
            2,   # 首段说明。
            31,  # table 1
            12,  # - 结论 1
            31,  # table 2
            2,   # 尾段总结。
            2,   # blk_p1
        ]

        # Read back full document and verify native tables round-trip to Markdown!
        doc = svc.read_doc("diary")
        assert "| 策略 | 成功率 | 耗时 |" in doc.markdown
        assert "| **Ours** | **96%** | `0.8ms` |" in doc.markdown
        assert "| gpu-node-a | GPU 0 |" in doc.markdown
        assert doc.markdown.index("首段说明。") < doc.markdown.index("| 策略 |")
        assert doc.markdown.index("| 策略 |") < doc.markdown.index("- 结论 1")
        assert doc.markdown.index("- 结论 1") < doc.markdown.index("| 节点 |")
        assert doc.markdown.index("| 节点 |") < doc.markdown.index("尾段总结。")
        assert doc.markdown.index("尾段总结。") < doc.markdown.index("今天开始搭建飞书 Agent。")

    def test_create_docx_with_initial_markdown_table(
        self,
        fake_feishu_client: FakeFeishuClient,
        test_settings: Settings,
    ) -> None:
        svc = FeishuDocService(fake_feishu_client, test_settings)
        md = (
            "# Freeze Schedule\n\n"
            "| Day | Task |\n"
            "| --- | --- |\n"
            "| Mon | Train<br>Eval |\n"
            "| Tue |  |\n"
        )
        created = svc.create_docx("Schedule", initial_markdown=md)
        assert created["status"] == "ok"
        assert created["created_blocks"] == 2

        doc_id = created["document_id"]
        doc = svc.read_doc(doc_id)
        assert "# Freeze Schedule" in doc.markdown
        assert "| Day | Task |" in doc.markdown
        assert "| Mon | Train<br>Eval |" in doc.markdown
        assert "| Tue |  |" in doc.markdown

        blocks = fake_feishu_client.list_document_blocks(doc_id)
        table_blocks = [b for b in blocks if b["block_type"] == 31]
        cell_blocks = [b for b in blocks if b["block_type"] == 32]
        assert len(table_blocks) == 1
        assert len(cell_blocks) == 6
        assert table_blocks[0]["table"]["property"]["header_row"] is True

    def test_lark_client_create_block_descendant_sdk_serialization_and_id_relations(
        self,
        test_settings: Settings,
    ) -> None:
        sdk = MagicMock()
        client = LarkFeishuClient(test_settings, sdk_client=sdk)

        md = (
            "| Col A | Col B |\n"
            "| :--- | ---: |\n"
            "| **x** |  |\n"
        )
        tbl = markdown_to_docx_blocks(md)[0]
        children_id, descendants = build_table_descendant_payloads(tbl, id_prefix="t0")[0]

        # Simulate Feishu returning ALL descendant blocks in `data.children` + `block_id_relations`
        sdk.docx.v1.document_block_descendant.create.return_value = _mock_sdk_response(
            data=SimpleNamespace(
                children=[
                    {"block_id": "dox_tbl_real", "parent_id": "dox1", "block_type": 31},
                    {"block_id": "dox_c1_real", "parent_id": "dox_tbl_real", "block_type": 32},
                    {"block_id": "dox_p1_real", "parent_id": "dox_c1_real", "block_type": 2},
                ],
                block_id_relations=[
                    {"temporary_block_id": "t0_0", "block_id": "dox_tbl_real"},
                    {"temporary_block_id": "t0_0_r0_c0", "block_id": "dox_c1_real"},
                ],
            )
        )

        created_top = client.create_block_descendant(
            "dox1",
            "dox1",
            children_id,
            descendants,
            index=3,
        )
        # Must return ONLY the top-level table block so caller index increments by 1!
        assert len(created_top) == 1
        assert created_top[0]["block_id"] == "dox_tbl_real"
        assert created_top[0]["block_type"] == 31

        # Verify actual lark-oapi RequestBody JSON matches Feishu Docx v1 schema!
        req = sdk.docx.v1.document_block_descendant.create.call_args.args[0]
        assert req.document_id == "dox1"
        assert req.block_id == "dox1"
        assert req.document_revision_id == -1
        marshaled = json.loads(lark.JSON.marshal(req.request_body))
        assert marshaled["index"] == 3
        assert marshaled["children_id"] == ["t0_0"]
        tbl_json = marshaled["descendants"][0]
        assert tbl_json["block_type"] == 31
        assert tbl_json["table"]["property"]["row_size"] == 2
        assert tbl_json["table"]["property"]["column_size"] == 2
        assert tbl_json["table"]["property"]["header_row"] is True
        assert "merge_info" not in tbl_json["table"]["property"]
        assert len(tbl_json["children"]) == 4

        cell_jsons = [b for b in marshaled["descendants"] if b["block_type"] == 32]
        assert len(cell_jsons) == 4
        assert all(c["table_cell"] == {} and len(c["children"]) == 1 for c in cell_jsons)

        # Right-aligned empty cell still serializes non-empty text_run with align=3
        text_jsons = [b for b in marshaled["descendants"] if b["block_type"] == 2]
        assert any(
            t["text"].get("style") == {"align": 3}
            and t["text"]["elements"] == [{"text_run": {"content": ""}}]
            for t in text_jsons
        )

        # Guard against >1000 descendants
        too_many = [{"block_id": f"b_{i}", "block_type": 2, "text": {"elements": [{"text_run": {"content": "x"}}]}} for i in range(1001)]
        with pytest.raises(FeishuAPIError, match="1000"):
            client.create_block_descendant("dox1", "dox1", ["b_0"], too_many)
