"""Tests for Feishu User OAuth 2.0 auto-refresh, Cloud Drive/Wiki service, and tiered approval MCP tools."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import Client

from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.feishu.docs_service import FeishuDocService
from feishu_agent.feishu.oauth import (
    DEFAULT_USER_OAUTH_SCOPES,
    FeishuUserAuthManager,
    build_authorize_url,
)
from feishu_agent.mcp_server.server import create_mcp_server
from feishu_agent.models import AgyTurnResult, UserOAuthToken
from feishu_agent.storage.store import StateStore, iso_utc, utc_now
from tests.conftest import FakeFeishuClient


class _DummyRunner:
    async def run_turn(self, **_: Any) -> AgyTurnResult:
        return AgyTurnResult(status="SUCCESS", response="ok")


class TestUserOAuthManager:
    def test_build_authorize_url_includes_offline_access_and_drive_scopes(self) -> None:
        url = build_authorize_url(
            app_id="cli_abc",
            redirect_uri="http://127.0.0.1:8765/callback",
            state="st_123",
            domain="feishu",
        )
        assert "accounts.feishu.cn/open-apis/authen/v1/authorize" in url
        assert "offline_access" in url
        assert "drive%3Adrive" in url
        assert "state=st_123" in url
        assert "offline_access" in DEFAULT_USER_OAUTH_SCOPES

    def test_token_persistence_and_auto_refresh_rotation(
        self,
        test_settings: Settings,
        state_store: StateStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mgr = FeishuUserAuthManager(test_settings, state_store)
        assert mgr.get_valid_access_token() is None
        assert mgr.get_status()["authorized"] is False

        # Seed a nearly-expired token
        expired_tok = UserOAuthToken(
            access_token="u-old-access",
            refresh_token="ur-old-refresh",
            scope="offline_access drive:drive",
            expires_at=iso_utc(utc_now() + timedelta(seconds=30)),
            refresh_expires_at=iso_utc(utc_now() + timedelta(days=20)),
            updated_at=iso_utc(),
        )
        state_store.upsert_oauth_token(expired_tok)

        refresh_calls: list[dict[str, Any]] = []

        class _FakeResp:
            def json(self) -> dict[str, Any]:
                return {
                    "code": 0,
                    "access_token": "u-new-access-999",
                    "refresh_token": "ur-new-refresh-999",
                    "expires_in": 7200,
                    "refresh_token_expires_in": 2592000,
                    "scope": "offline_access drive:drive",
                }

        def _fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float):
            refresh_calls.append({"url": url, "json": json})
            return _FakeResp()

        monkeypatch.setattr(httpx, "post", _fake_post)

        tok = mgr.get_valid_access_token()
        assert tok == "u-new-access-999"
        assert len(refresh_calls) == 1
        assert refresh_calls[0]["json"]["grant_type"] == "refresh_token"
        assert refresh_calls[0]["json"]["refresh_token"] == "ur-old-refresh"

        # Subsequent call uses cached fresh token without hitting network again
        assert mgr.get_valid_access_token() == "u-new-access-999"
        assert len(refresh_calls) == 1

        stored = state_store.get_oauth_token()
        assert stored is not None
        assert stored.refresh_token == "ur-new-refresh-999"
        assert mgr.get_status()["authorized"] is True


class TestDriveAndWikiMCPWithApprovals:
    async def test_drive_wiki_read_create_and_tiered_move_delete_approvals(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        docs_svc = FeishuDocService(fake_feishu_client, test_settings)
        server = create_mcp_server(test_settings, docs_service=docs_svc, store=state_store)
        orch = BridgeOrchestrator(
            settings=test_settings,
            client=fake_feishu_client,
            docs_service=docs_svc,
            agy_runner=_DummyRunner(),
            store=state_store,
        )
        turn = state_store.create_active_turn(
            chat_id="oc_drive_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
        )

        async with Client(server) as client:
            # 1. Read Drive root & list files & search
            root = await client.call_tool("get_drive_root", {})
            assert not root.is_error
            root_data = root.structured_content or json.loads(root.content[0].text)
            assert root_data["token"] == "fldcnRoot001"

            listed = await client.call_tool("list_drive_files", {})
            listed_data = listed.structured_content or json.loads(listed.content[0].text)
            assert len(listed_data["files"]) == 1
            assert listed_data["files"][0]["token"] == "doxcnDiary123"

            searched = await client.call_tool("search_drive_docs", {"query": "日记"})
            search_data = searched.structured_content or json.loads(searched.content[0].text)
            assert search_data["total"] == 1

            # 2. Wiki spaces & nodes
            spaces = await client.call_tool("list_wiki_spaces", {})
            spaces_data = spaces.structured_content or json.loads(spaces.content[0].text)
            assert spaces_data["items"][0]["space_id"] == "spc_001"

            nodes = await client.call_tool("list_wiki_nodes", {"space_id": "spc_001"})
            nodes_data = nodes.structured_content or json.loads(nodes.content[0].text)
            assert nodes_data["items"][0]["node_token"] == "wikcnWeekly456"

            # 3. Low-risk direct create: folder + docx with initial markdown
            folder_res = await client.call_tool(
                "create_drive_folder",
                {"name": "2026归档", "turn_token": turn.turn_token},
            )
            folder_data = folder_res.structured_content or json.loads(folder_res.content[0].text)
            archive_folder = folder_data["token"]
            assert archive_folder in fake_feishu_client.drive_files

            doc_res = await client.call_tool(
                "create_docx",
                {
                    "title": "整理索引",
                    "folder_token": archive_folder,
                    "initial_markdown": "# 索引\n\n- 2026 日记",
                    "turn_token": turn.turn_token,
                },
            )
            doc_data = doc_res.structured_content or json.loads(doc_res.content[0].text)
            created_doc_id = doc_data["document_id"]
            assert doc_data["created_blocks"] == 2
            assert "索引" in fake_feishu_client.get_document_raw_content(created_doc_id)

            # 4. High-risk MOVE: staged, NOT moved until approved
            move_res = await client.call_tool(
                "propose_move_drive_file",
                {
                    "file_token": "doxcnDiary123",
                    "file_type": "docx",
                    "target_folder_token": archive_folder,
                    "file_name": "2026 日记",
                    "target_folder_name": "2026归档",
                    "turn_token": turn.turn_token,
                },
            )
            move_data = move_res.structured_content or json.loads(move_res.content[0].text)
            assert move_data["status"] == "pending_approval"
            move_apr_id = move_data["approval_id"]
            # Still in root before approval!
            assert fake_feishu_client.drive_files["doxcnDiary123"]["parent_token"] == "fldcnRoot001"

            # Approve move via orchestrator -> executes move
            resolved_move = await orch.resolve_approval(move_apr_id, "ou_owner_1", "approve")
            assert resolved_move.status == "executed"
            assert fake_feishu_client.drive_files["doxcnDiary123"]["parent_token"] == archive_folder
            assert "移动到文件夹" in (resolved_move.result_message or "")

            # 5. High-risk DELETE: staged, NOT deleted until approved
            del_res = await client.call_tool(
                "propose_delete_drive_file",
                {
                    "file_token": created_doc_id,
                    "file_type": "docx",
                    "file_name": "整理索引",
                    "turn_token": turn.turn_token,
                },
            )
            del_data = del_res.structured_content or json.loads(del_res.content[0].text)
            assert del_data["status"] == "pending_approval"
            assert created_doc_id in fake_feishu_client.drive_files

            resolved_del = await orch.resolve_approval(
                del_data["approval_id"],
                "ou_owner_1",
                "approve",
            )
            assert resolved_del.status == "executed"
            assert created_doc_id not in fake_feishu_client.drive_files
            assert "移入回收站" in (resolved_del.result_message or "")

    async def test_batch_approval_card_confirm_all_and_auto_approve_modes(
        self,
        test_settings: Settings,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        from feishu_agent.models import CardActionEvent, IncomingMessage

        docs_svc = FeishuDocService(fake_feishu_client, test_settings)
        folder = docs_svc.create_drive_folder("BatchTarget")["token"]
        doc1 = docs_svc.create_docx("Doc1")["document_id"]
        doc2 = docs_svc.create_docx("Doc2")["document_id"]
        doc3 = docs_svc.create_docx("Doc3")["document_id"]

        server = create_mcp_server(test_settings, docs_service=docs_svc, store=state_store)
        orch = BridgeOrchestrator(
            settings=test_settings,
            client=fake_feishu_client,
            docs_service=docs_svc,
            agy_runner=_DummyRunner(),
            store=state_store,
        )
        await orch.start()
        try:
            # 1. Stage 2 move proposals -> _dispatch_unnotified_approvals sends 1 merged batch card
            turn = state_store.create_active_turn(
                chat_id="oc_batch_1",
                requester_open_id="ou_owner_1",
                workspace_name="demo",
                doc_alias="diary",
            )
            async with Client(server) as client:
                r1 = await client.call_tool(
                    "propose_move_drive_file",
                    {
                        "file_token": doc1,
                        "file_type": "docx",
                        "target_folder_token": folder,
                        "file_name": "Doc1",
                        "turn_token": turn.turn_token,
                    },
                )
                r2 = await client.call_tool(
                    "propose_move_drive_file",
                    {
                        "file_token": doc2,
                        "file_type": "docx",
                        "target_folder_token": folder,
                        "file_name": "Doc2",
                        "turn_token": turn.turn_token,
                    },
                )
                d1 = r1.structured_content or json.loads(r1.content[0].text)
                d2 = r2.structured_content or json.loads(r2.content[0].text)
                assert d1["status"] == "pending_approval" and d2["status"] == "pending_approval"

            await orch._dispatch_unnotified_approvals("oc_batch_1")
            # Only ONE consolidated batch card sent (not 2 separate cards!)
            assert len(fake_feishu_client.sent_messages) == 1
            batch_card = fake_feishu_client.sent_messages[0]["card"]
            assert "批量操作审批（共 2 项）" in batch_card["header"]["title"]["content"]

            # 2. `/confirm all` executes both items and updates the shared batch card
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_confirm_all",
                    message_id="om_confirm_all",
                    chat_id="oc_batch_1",
                    chat_type="p2p",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/confirm all",
                )
            )
            assert fake_feishu_client.drive_files[doc1]["parent_token"] == folder
            assert fake_feishu_client.drive_files[doc2]["parent_token"] == folder
            assert state_store.list_pending_approvals("oc_batch_1") == []

            # 3. Enable `/autoapprove move` in session -> move executes immediately, delete still stages!
            await orch.handle_message(
                IncomingMessage(
                    event_id="evt_auto_move",
                    message_id="om_auto_move",
                    chat_id="oc_batch_1",
                    chat_type="p2p",
                    sender_open_id="ou_owner_1",
                    msg_type="text",
                    text="/autoapprove move",
                )
            )
            async with Client(server) as client:
                auto_mv = await client.call_tool(
                    "propose_move_drive_file",
                    {
                        "file_token": doc3,
                        "file_type": "docx",
                        "target_folder_token": folder,
                        "file_name": "Doc3",
                        "turn_token": turn.turn_token,
                    },
                )
                mv_data = auto_mv.structured_content or json.loads(auto_mv.content[0].text)
                assert mv_data["status"] == "executed"
                assert mv_data["auto_approved"] is True
                assert fake_feishu_client.drive_files[doc3]["parent_token"] == folder

                # Delete is still gated under `move` mode!
                staged_del = await client.call_tool(
                    "propose_delete_drive_file",
                    {
                        "file_token": doc3,
                        "file_type": "docx",
                        "file_name": "Doc3",
                        "turn_token": turn.turn_token,
                    },
                )
                del_data = staged_del.structured_content or json.loads(staged_del.content[0].text)
                assert del_data["status"] == "pending_approval"

            # 4. Batch cancel button via CardActionEvent works cleanly
            resp_cancel = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id="om_card_batch_x",
                    action_value={
                        "action": "cancel_batch",
                        "approval_ids": [del_data["approval_id"]],
                    },
                )
            )
            assert resp_cancel["toast"]["type"] in ("info", "success")
        finally:
            await orch.stop()

    async def test_upload_file_to_drive_with_rename_and_security_guards(
        self,
        test_settings: Settings,
        tmp_workspace: Path,
        tmp_path: Path,
        state_store: StateStore,
        fake_feishu_client: FakeFeishuClient,
    ) -> None:
        docs_svc = FeishuDocService(fake_feishu_client, test_settings)
        server = create_mcp_server(test_settings, docs_service=docs_svc, store=state_store)
        turn = state_store.create_active_turn(
            chat_id="oc_drive_upload",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
        )

        # Create target folder & local files (workspace + active turn media + other turn media + outside + .env)
        folder = docs_svc.create_drive_folder("2026-12-21_2026-12-25")["token"]

        ws_pdf = tmp_workspace / "receipt_raw.pdf"
        ws_pdf.write_bytes(b"%PDF-1.4 fake receipt content")

        turn_img = test_settings.resolved_media_dir / turn.turn_token / "img_raw.jpg"
        turn_img.parent.mkdir(parents=True, exist_ok=True)
        turn_img.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 32)

        other_turn_img = test_settings.resolved_media_dir / "turn_other" / "secret.jpg"
        other_turn_img.parent.mkdir(parents=True, exist_ok=True)
        other_turn_img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)

        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("outside", encoding="utf-8")

        env_file = tmp_workspace / ".env"
        env_file.write_text("FEISHU_APP_SECRET=topsecret\n", encoding="utf-8")

        empty_file = tmp_workspace / "empty.txt"
        empty_file.write_bytes(b"")

        async with Client(server) as client:
            # 1. Upload active-turn media image into target folder with Chinese renamed file_name
            res1 = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(turn_img),
                    "folder_token": folder,
                    "file_name": "2026-12-21_0847_库迪咖啡_8.90元.jpg",
                    "turn_token": turn.turn_token,
                },
            )
            assert not res1.is_error
            d1 = res1.structured_content or json.loads(res1.content[0].text)
            assert d1["status"] == "ok"
            assert d1["file_name"] == "2026-12-21_0847_库迪咖啡_8.90元.jpg"
            assert d1["folder_token"] == folder
            assert d1["file_token"] in fake_feishu_client.drive_files
            assert (
                fake_feishu_client.drive_files[d1["file_token"]]["name"]
                == "2026-12-21_0847_库迪咖啡_8.90元.jpg"
            )
            assert fake_feishu_client.drive_files[d1["file_token"]]["parent_token"] == folder

            # 2. Upload workspace PDF to My Space root (empty folder_token & default file_name)
            res2 = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(ws_pdf),
                    "turn_token": turn.turn_token,
                },
            )
            assert not res2.is_error
            d2 = res2.structured_content or json.loads(res2.content[0].text)
            assert d2["file_name"] == "receipt_raw.pdf"
            assert d2["folder_token"] == fake_feishu_client.drive_root_token

            # 3. Reject invalid remote file_name with path separator
            bad_name = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(ws_pdf),
                    "folder_token": folder,
                    "file_name": "../escape.pdf",
                    "turn_token": turn.turn_token,
                },
            )
            assert bad_name.is_error

            # 4. Reject empty file
            bad_empty = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(empty_file),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert bad_empty.is_error

            # 5. Reject .env secret file even inside workspace
            bad_env = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(env_file),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert bad_env.is_error
            assert "protected" in bad_env.content[0].text

            # 6. Reject other turn's media file
            bad_other_turn = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(other_turn_img),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert bad_other_turn.is_error
            assert "active turn" in bad_other_turn.content[0].text

            # 7. Reject outside workspace when allow_all_local_files=False
            bad_outside = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(outside_file),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert bad_outside.is_error

            # 8. Reject bogus turn_token
            bad_tok = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(ws_pdf),
                    "folder_token": folder,
                    "turn_token": "turn_bogus_invalid",
                },
            )
            assert bad_tok.is_error

        # 9. Even with allow_all_local_files=True, outside normal file succeeds while DB & .env stay blocked
        relaxed = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(update={"allow_all_local_files": True})
            }
        )
        relaxed_server = create_mcp_server(
            relaxed,
            docs_service=FeishuDocService(fake_feishu_client, relaxed),
            store=state_store,
        )
        async with Client(relaxed_server) as client:
            ok_outside = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(outside_file),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert not ok_outside.is_error

            rej_db = await client.call_tool(
                "upload_file_to_drive",
                {
                    "local_file_path": str(relaxed.resolved_db_path),
                    "folder_token": folder,
                    "turn_token": turn.turn_token,
                },
            )
            assert rej_db.is_error
            assert "protected" in rej_db.content[0].text

        logs = state_store.list_recent_audit_logs(limit=30)
        assert any(log.action == "upload_file_to_drive" and log.status == "ok" for log in logs)
        assert any(log.action == "upload_file_to_drive" and log.status == "rejected" for log in logs)


class TestLarkClientChunkedDriveUpload:
    def test_chunked_upload_uses_fresh_request_options(
        self,
        test_settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from types import SimpleNamespace

        from feishu_agent.feishu import client as client_mod
        from feishu_agent.feishu.client import LarkFeishuClient

        monkeypatch.setattr(client_mod, "DRIVE_UPLOAD_ALL_MAX_BYTES", 10)

        calls: list[tuple[str, Any, Any]] = []

        def _ok_resp(data: dict[str, Any]) -> Any:
            return SimpleNamespace(success=lambda: True, data=data)

        class _FakeFileAPI:
            def upload_prepare(self, req: Any, opt: Any = None) -> Any:
                calls.append(("prepare", req, opt))
                return _ok_resp({"upload_id": "up_123", "block_size": 6, "block_num": 3})

            def upload_part(self, req: Any, opt: Any = None) -> Any:
                calls.append(("part", req, opt))
                return _ok_resp({})

            def upload_finish(self, req: Any, opt: Any = None) -> Any:
                calls.append(("finish", req, opt))
                return _ok_resp({"file_token": "boxcnChunked999", "url": "https://my.feishu.cn/file/boxcnChunked999"})

        fake_sdk = SimpleNamespace(
            drive=SimpleNamespace(v1=SimpleNamespace(file=_FakeFileAPI()))
        )

        class _FakeUserAuth:
            def get_valid_access_token(self) -> str:
                return "u-token-1"

        c = LarkFeishuClient(
            test_settings,
            sdk_client=fake_sdk,  # type: ignore[arg-type]
            user_auth=_FakeUserAuth(),  # type: ignore[arg-type]
        )
        payload = b"0123456789ABCDEF"  # 16 bytes -> 3 chunks of 6, 6, 4
        res = c.upload_file_to_drive("fld_target", "big.bin", payload)

        assert res["file_token"] == "boxcnChunked999"
        assert [name for name, _, _ in calls] == ["prepare", "part", "part", "part", "finish"]
        # Each call receives a distinct RequestOption object (no Content-Type header bleed)
        opts = [opt for _, _, opt in calls]
        assert len({id(o) for o in opts}) == 5
        part_sizes = [req.request_body.size for name, req, _ in calls if name == "part"]
        assert part_sizes == [6, 6, 4]
