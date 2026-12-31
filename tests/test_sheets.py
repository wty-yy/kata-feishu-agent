"""Comprehensive unit tests for Feishu Spreadsheets (电子表格) & Drive-import support."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.bridge.orchestrator import _format_execution_result
from feishu_agent.exceptions import DocumentAccessError, FeishuAPIError
from feishu_agent.feishu.cards import _format_action_type_label
from feishu_agent.feishu.client import LarkFeishuClient
from feishu_agent.feishu.docs_service import FeishuDocService
from feishu_agent.feishu.oauth import DEFAULT_USER_OAUTH_SCOPES, build_authorize_url
from feishu_agent.feishu.sheets import (
    col_index_to_letter,
    col_letter_to_index,
    expand_range_for_values,
    normalize_style_dict,
    parse_sheet_target,
)
from feishu_agent.mcp_server.server import create_mcp_server


def test_oauth_scopes_include_feishu_sheets() -> None:
    assert "sheets:spreadsheet" in DEFAULT_USER_OAUTH_SCOPES
    assert "sheets:spreadsheet:readonly" in DEFAULT_USER_OAUTH_SCOPES
    url = build_authorize_url(
        app_id="cli_demo",
        redirect_uri="http://127.0.0.1:8765/callback",
        state="st1",
    )
    assert "sheets%3Aspreadsheet" in url
    assert "sheets%3Aspreadsheet%3Areadonly" in url


def test_sheet_url_and_column_helpers() -> None:
    assert parse_sheet_target("https://my.feishu.cn/sheets/shtcnAbc123456?sheet=abc") == (
        "sheet",
        "shtcnAbc123456",
        "https://my.feishu.cn/sheets/shtcnAbc123456?sheet=abc",
    )
    assert parse_sheet_target("https://my.feishu.cn/wiki/wikcnSheet999") == (
        "wiki",
        "wikcnSheet999",
        "https://my.feishu.cn/wiki/wikcnSheet999",
    )
    assert parse_sheet_target("shtcnRawToken88") == ("sheet", "shtcnRawToken88", None)

    with pytest.raises(DocumentAccessError):
        parse_sheet_target("https://my.feishu.cn/docx/doxcnNotASheet")

    assert col_letter_to_index("A") == 1
    assert col_letter_to_index("Z") == 26
    assert col_letter_to_index("AA") == 27
    assert col_index_to_letter(1) == "A"
    assert col_index_to_letter(26) == "Z"
    assert col_index_to_letter(27) == "AA"

    assert expand_range_for_values("A1", [["a", "b", "c"], [1, 2, 3]]) == "A1:C2"
    assert expand_range_for_values("B3", [["x", "y"]]) == "B3:C3"
    assert expand_range_for_values("A1:Z10", [["x"]]) == "A1:Z10"


def test_normalize_style_dict_builds_feishu_v2_schema() -> None:
    style = normalize_style_dict(
        bold=True,
        italic=False,
        font_size="12",
        text_decoration="underline",
        fore_color="#FFFFFF",
        back_color="#1F4E78",
        h_align="center",
        v_align="middle",
        border_type="full_border",
        border_color="#CCCCCC",
        formatter="#,##0.00",
    )
    assert style == {
        "font": {"bold": True, "italic": False, "fontSize": "12pt/1.5"},
        "textDecoration": 1,
        "foreColor": "#FFFFFF",
        "backColor": "#1F4E78",
        "hAlign": 1,
        "vAlign": 1,
        "borderType": "FULL_BORDER",
        "borderColor": "#CCCCCC",
        "formatter": "#,##0.00",
    }


def test_raw_user_http_adds_sheets_scope_hint_on_99991672(
    test_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _StubAuth:
        def get_valid_access_token(self) -> str:
            return "u-token"

    class _FakeResp:
        headers = {"x-tt-logid": "log-1"}

        def json(self) -> dict[str, Any]:
            return {"code": 99991672, "msg": "Access denied. One of the following scopes is required."}

    monkeypatch.setattr("feishu_agent.feishu.client.httpx.request", lambda *a, **kw: _FakeResp())
    client = LarkFeishuClient(test_settings, sdk_client=object(), user_auth=_StubAuth())  # type: ignore[arg-type]
    with pytest.raises(FeishuAPIError) as exc_info:
        client.get_spreadsheet("shtcnTest123")
    assert exc_info.value.code == 99991672
    assert "sheets:spreadsheet" in str(exc_info.value)
    assert "feishu-agent auth-user" in str(exc_info.value)


def test_import_file_to_sheet_polls_and_validates(
    fake_feishu_client: Any, test_settings: Any, tmp_workspace: Path
) -> None:
    svc = FeishuDocService(fake_feishu_client, test_settings)
    fake_feishu_client.import_polls_before_done = 2

    xlsx = tmp_workspace / "annual_report.xlsx"
    xlsx.write_bytes(b"PK\x03\x04fake-xlsx-payload")

    res = svc.import_file_to_sheet(
        str(xlsx),
        folder_token="fldTarget01",
        title="2026年度工作汇总",
        poll_interval_seconds=0.05,
    )
    assert res["status"] == "imported"
    assert res["title"] == "2026年度工作汇总"
    assert res["folder_token"] == "fldTarget01"
    assert res["spreadsheet_token"].startswith("shtcn_")
    assert "/sheets/" in res["url"]
    assert fake_feishu_client.import_poll_counts[res["ticket"]] == 2
    assert any(m["kind"] == "import_media" and m["obj_type"] == "sheet" for m in fake_feishu_client.uploaded_media)

    bad_ext = tmp_workspace / "note.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentAccessError, match="Unsupported file extension"):
        svc.import_file_to_sheet(str(bad_ext))

    empty_csv = tmp_workspace / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(DocumentAccessError, match="empty"):
        svc.import_file_to_sheet(str(empty_csv))


def test_full_sheets_crud_styling_tabs_dimensions_filter_and_find_replace(
    fake_feishu_client: Any, test_settings: Any
) -> None:
    svc = FeishuDocService(fake_feishu_client, test_settings)

    # 1. Create spreadsheet with initial tab rename, header values, styling, and frozen header row
    created = svc.create_spreadsheet(
        "实验数据汇总",
        folder_token="fldLab01",
        initial_sheet_title="主表",
        initial_values=[
            ["项目", "状态", "得分"],
            ["SLAM", "完成", 95],
            ["VLA", "进行中", 88],
        ],
        header_style=True,
        freeze_header_row=True,
    )
    tok = created["spreadsheet_token"]
    assert created["status"] == "created"
    assert created["initial_sheet_title"] == "主表"
    assert created["rows_written"] == 3
    assert len(fake_feishu_client.sheet_styles) == 1
    assert fake_feishu_client.sheet_styles[0]["style"]["font"]["bold"] is True

    # 2. Info via URL & Wiki-backed sheet URL
    info = svc.get_spreadsheet_info(created["url"])
    assert info["title"] == "实验数据汇总"
    assert info["sheet_count"] == 1
    assert info["sheets"][0]["title"] == "主表"
    assert info["sheets"][0]["frozen_row_count"] == 1

    fake_feishu_client.wiki_nodes["wikSheetNode1"] = {
        "node_token": "wikSheetNode1",
        "obj_token": tok,
        "obj_type": "sheet",
        "title": "Wiki 电子表格",
    }
    wiki_info = svc.get_spreadsheet_info("https://my.feishu.cn/wiki/wikSheetNode1")
    assert wiki_info["spreadsheet_token"] == tok

    # 3. Rename spreadsheet
    renamed = svc.update_spreadsheet_title(tok, "实验数据总表v2")
    assert renamed["title"] == "实验数据总表v2"

    # 4. Read single & batch + append/prepend
    rd = svc.read_sheet(tok, sheet_id_or_name="主表", cell_range="A1:C3")
    assert rd["returned_rows"] == 3
    assert rd["values"][1][0] == "SLAM"

    svc.append_sheet_rows(tok, [["具身导航", "完成", 92]], sheet_id_or_name="主表")
    svc.append_sheet_rows(tok, [["总标题"]], sheet_id_or_name="主表", prepend=True)
    rd2 = svc.read_sheet(tok, sheet_id_or_name="主表", max_rows=2)
    assert rd2["total_rows"] == 5
    assert rd2["returned_rows"] == 2
    assert rd2["truncated"] is True
    assert rd2["values"][0][0] == "总标题"

    # 5. Write single (anchor auto-expansion) & batch
    wr = svc.write_sheet(tok, sheet_id_or_name="主表", cell_range="A1", values=[["A", "B"], ["foo", "bar"]])
    assert wr["updated_range"].endswith("!A1:B2")
    bwr = svc.write_sheet(
        tok,
        value_ranges=[{"sheet_id_or_name": "主表", "range": "A1", "values": [["Old", "Val"], ["Old2", "Val2"]]}],
    )
    assert bwr["ranges_count"] == 1

    # 6. Find & replace
    found = svc.find_in_sheet(tok, "Old", sheet_id_or_name="主表")
    assert found["matched_cells"] == ["A1", "A2"]
    rep = svc.replace_in_sheet(tok, "Old", "New", sheet_id_or_name="主表")
    assert rep["rows_count"] == 2
    assert svc.read_sheet(tok, sheet_id_or_name="主表")["values"][0][0] == "New"

    # 7. Style + batch style + merge + unmerge
    st = svc.style_sheet(
        tok,
        sheet_id_or_name="主表",
        cell_range="A1:B1",
        bold=True,
        back_color="#D9E2F3",
        h_align="center",
        merge_type="MERGE_ALL",
    )
    assert "style" in st["actions"]
    assert "merge:MERGE_ALL" in st["actions"]
    svc.style_sheet(tok, sheet_id_or_name="主表", cell_range="A1:B1", unmerge=True)
    assert fake_feishu_client.sheet_merges[-1]["action"] == "unmerge"

    # 8. Tabs management (add, copy, rename, update_properties)
    svc.manage_sheet_tabs(tok, "add", title="明细表")
    svc.manage_sheet_tabs(tok, "copy", sheet_id_or_name="明细表", title="明细备份")
    svc.manage_sheet_tabs(tok, "rename", sheet_id_or_name="明细备份", title="归档表")
    svc.manage_sheet_tabs(tok, "update_properties", sheet_id_or_name="归档表", hidden=True, frozen_row_count=2)
    tabs = svc.get_spreadsheet_info(tok)["sheets"]
    assert [t["title"] for t in tabs] == ["主表", "明细表", "归档表"]
    assert tabs[2]["hidden"] is True
    assert tabs[2]["frozen_row_count"] == 2

    # 9. Dimensions: verify 1-based -> 0-based translation for insert & move, 1-based for update
    svc.manage_sheet_dimensions(tok, "add", "ROWS", sheet_id_or_name="主表", length=10)
    svc.manage_sheet_dimensions(tok, "insert", "ROWS", sheet_id_or_name="主表", start_index=2, end_index=4, inherit_style="BEFORE")
    svc.manage_sheet_dimensions(tok, "update", "COLUMNS", sheet_id_or_name="主表", start_index=1, end_index=3, fixed_size=180)
    svc.manage_sheet_dimensions(tok, "move", "ROWS", sheet_id_or_name="主表", start_index=2, end_index=3, destination_index=1)
    assert fake_feishu_client.sheet_dim_ops[0]["op"] == "add"
    assert fake_feishu_client.sheet_dim_ops[0]["length"] == 10
    assert fake_feishu_client.sheet_dim_ops[1]["op"] == "insert"
    assert (fake_feishu_client.sheet_dim_ops[1]["start_index"], fake_feishu_client.sheet_dim_ops[1]["end_index"]) == (1, 4)
    assert fake_feishu_client.sheet_dim_ops[2]["op"] == "update"
    assert (fake_feishu_client.sheet_dim_ops[2]["start_index"], fake_feishu_client.sheet_dim_ops[2]["end_index"]) == (1, 3)
    assert fake_feishu_client.sheet_dim_ops[3]["op"] == "move"
    assert (
        fake_feishu_client.sheet_dim_ops[3]["start_index"],
        fake_feishu_client.sheet_dim_ops[3]["end_index"],
        fake_feishu_client.sheet_dim_ops[3]["destination_index"],
    ) == (1, 3, 0)

    # 10. Auto-filter CRUD
    svc.manage_sheet_filter(tok, "create", sheet_id_or_name="主表", cell_range="A1:C10")
    flt = svc.manage_sheet_filter(tok, "get", sheet_id_or_name="主表")
    assert flt["filter"]["range"].endswith("!A1:C10")
    svc.manage_sheet_filter(
        tok,
        "update",
        sheet_id_or_name="主表",
        col="A",
        condition={"filter_type": "text", "compare_type": "contains", "expected": ["New"]},
    )
    svc.manage_sheet_filter(tok, "delete", sheet_id_or_name="主表")
    assert svc.manage_sheet_filter(tok, "get", sheet_id_or_name="主表")["filter"] == {}


def test_high_risk_sheet_deletions_approval_flow_and_mcp_registration(
    fake_feishu_client: Any, test_settings: Any, state_store: Any, tmp_workspace: Path
) -> None:
    svc = FeishuDocService(fake_feishu_client, test_settings)
    created = svc.create_spreadsheet("测试删除审批")
    tok = created["spreadsheet_token"]
    svc.manage_sheet_tabs(tok, "add", title="临时表")

    turn = state_store.create_active_turn(
        chat_id="oc_chat_1",
        requester_open_id="ou_allowed_1",
        workspace_name="demo",
        doc_alias="diary",
        reply_to_message_id="om_msg_1",
    )

    mcp = create_mcp_server(test_settings, store=state_store, docs_service=svc)

    async def _run_mcp_checks() -> None:
        async with Client(mcp) as client:
            listed = await client.list_tools()
            names = {t.name for t in listed.tools}
            expected = {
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
            }
            assert expected.issubset(names)

            # Call import_file_to_sheet through MCP
            xlsx = tmp_workspace / "mcp_import.xlsx"
            xlsx.write_bytes(b"PK\x03\x04mcp-xlsx")
            imp_res = await client.call_tool(
                "import_file_to_sheet",
                {
                    "local_file_path": str(xlsx),
                    "folder_token": "fldMcp01",
                    "title": "MCP导入测试",
                    "turn_token": turn.turn_token,
                },
            )
            imp_data = json.loads(imp_res.content[0].text)
            assert imp_data["status"] == "imported"
            assert imp_data["title"] == "MCP导入测试"

            # Call propose_delete_sheet_tab -> stages approval (does NOT delete yet)
            tab_res = await client.call_tool(
                "propose_delete_sheet_tab",
                {
                    "target_or_token": tok,
                    "sheet_id_or_name": "临时表",
                    "turn_token": turn.turn_token,
                    "reason": "清理测试标签页",
                },
            )
            tab_prop = json.loads(tab_res.content[0].text)
            assert tab_prop["status"] == "pending_approval"
            assert len(svc.get_spreadsheet_info(tok)["sheets"]) == 2

            approval_tab = state_store.get_pending_approval(tab_prop["approval_id"])
            assert approval_tab is not None
            assert approval_tab.action_type == "delete_sheet_tab"
            assert _format_action_type_label(approval_tab.action_type) == "删除电子表格工作表 (delete_sheet_tab)"

            exec_tab = svc.execute_approved_action(approval_tab)
            assert exec_tab["status"] == "executed"
            assert "临时表" in _format_execution_result(exec_tab)
            assert len(svc.get_spreadsheet_info(tok)["sheets"]) == 1

            # Deleting the last remaining worksheet is refused
            with pytest.raises(DocumentAccessError, match="only remaining worksheet"):
                svc.prepare_delete_sheet_tab(tok, "Sheet1")

            # Call propose_delete_sheet_dimension -> stages approval, then executes
            dim_res = await client.call_tool(
                "propose_delete_sheet_dimension",
                {
                    "target_or_token": tok,
                    "major_dimension": "ROWS",
                    "start_index": 3,
                    "end_index": 5,
                    "turn_token": turn.turn_token,
                },
            )
            dim_prop = json.loads(dim_res.content[0].text)
            assert dim_prop["status"] == "pending_approval"
            approval_dim = state_store.get_pending_approval(dim_prop["approval_id"])
            assert approval_dim is not None
            assert _format_action_type_label(approval_dim.action_type) == "删除电子表格行/列 (delete_sheet_dimension)"
            exec_dim = svc.execute_approved_action(approval_dim)
            assert exec_dim["status"] == "executed"
            assert "3–5" in _format_execution_result(exec_dim)
            assert fake_feishu_client.sheet_dim_ops[-1]["op"] == "delete"
            assert (fake_feishu_client.sheet_dim_ops[-1]["start_index"], fake_feishu_client.sheet_dim_ops[-1]["end_index"]) == (3, 5)

    asyncio.run(_run_mcp_checks())

    # PromptBuilder advertises new Feishu Sheets tools
    pb = PromptBuilder(test_settings)
    prompt = pb.build_turn_prompt(
        user_text="帮我创建一个飞书电子表格",
        chat_id="oc_chat_1",
        requester_open_id="ou_allowed_1",
        workspace_name="demo",
        workspace_path=tmp_workspace,
        doc_alias="diary",
        doc_target=None,
        turn_token=turn.turn_token,
        configured_docs=[],
        attachments=[],
        is_group=True,
    )
    assert "import_file_to_sheet" in prompt
    assert "create_spreadsheet" in prompt
    assert "propose_delete_sheet_tab" in prompt
    assert "propose_delete_sheet_dimension" in prompt
