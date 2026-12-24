"""Cross-module end-to-end integration tests wiring all real feishu-agent components together.

Wires REAL:
  - FeishuDocService (Markdown <-> Docx, Wiki v2 -> Docx v1, tiered prepare/execute)
  - MediaManager (turn-scoped attachment staging & path sanitization)
  - create_mcp_server (real MCP JSON-RPC tool execution via `mcp.Client`)
  - PromptBuilder (context, turn_token, attachment paths, security boundaries)
  - BridgeOrchestrator (dedup, auth, per-chat FIFO, card updates, atomic CAS approvals)
  - FeishuWSBridge (lark-oapi event/callback parsing & response wrapping)
  - StateStore (SQLite WAL mode shared across bridge and MCP server)

Mocks ONLY external network/LLM boundaries (`FakeFeishuClient` and an MCP-calling `FakeAgyRunner`),
plus live CLI subprocess verification for `feishu-agent --help`, `doctor`, and `install-mcp --dry-run`.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lark_oapi as lark
from mcp import Client as MCPClient

from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.feishu.docs_service import FeishuDocService
from feishu_agent.feishu.media import MediaManager
from feishu_agent.feishu.ws_bridge import FeishuWSBridge
from feishu_agent.mcp_server.server import create_mcp_server
from feishu_agent.models import AgyStreamEvent, AgyTurnResult, CardActionEvent, IncomingMessage
from feishu_agent.protocols import StreamEventCallback
from feishu_agent.storage.store import StateStore
from tests.conftest import FakeFeishuClient

_TURN_TOKEN_RE = re.compile(r"`(turn_[0-9a-f]+)`")
_ATTACHMENT_PATH_RE = re.compile(r"->\s*`([^`]+)`")


def _extract_mcp_json(call_result: Any) -> dict[str, Any]:
    assert not call_result.is_error, f"Unexpected MCP tool error: {call_result.content}"
    if call_result.structured_content is not None:
        return dict(call_result.structured_content)
    assert call_result.content
    return json.loads(call_result.content[0].text)


def _extract_turn_token(prompt: str) -> str:
    match = _TURN_TOKEN_RE.search(prompt)
    assert match is not None, f"turn_token missing from prompt:\n{prompt}"
    return match.group(1)


def _extract_attachment_paths(prompt: str) -> list[str]:
    return _ATTACHMENT_PATH_RE.findall(prompt)


class MCPDrivingAgyRunner:
    """Fake AgyRunnerProtocol that actually drives the real MCP server over an MCP Client session."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.recorded_prompts: list[str] = []

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        on_event: StreamEventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AgyTurnResult:
        self.recorded_prompts.append(prompt)
        return await self._handler(
            prompt=prompt,
            workspace_path=workspace_path,
            conversation_id=conversation_id,
            model=model,
            on_event=on_event,
            cancel_event=cancel_event,
        )


def _build_real_stack(
    settings: Settings,
    client: FakeFeishuClient,
    store: StateStore,
    runner_handler: Any,
) -> tuple[FeishuDocService, MediaManager, PromptBuilder, Any, BridgeOrchestrator, MCPDrivingAgyRunner]:
    docs_service = FeishuDocService(client, settings)
    media_manager = MediaManager(client, settings.resolved_media_dir)
    prompt_builder = PromptBuilder(settings)
    mcp_server = create_mcp_server(settings, docs_service=docs_service, store=store)
    runner = MCPDrivingAgyRunner(runner_handler)
    orchestrator = BridgeOrchestrator(
        settings=settings,
        client=client,
        docs_service=docs_service,
        agy_runner=runner,
        store=store,
        media_manager=media_manager,
        prompt_builder=prompt_builder,
    )
    return docs_service, media_manager, prompt_builder, mcp_server, orchestrator, runner


async def test_e2e_incoming_image_download_prompt_and_mcp_upload(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    """Incoming image -> MediaManager -> PromptBuilder -> MCP upload_image_to_doc -> FakeFeishuClient."""
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x11\x22\x33\x44" * 16
    fake_feishu_client.resources[("om_img_e2e", "img_v3_chart", "image")] = png_bytes

    observed: dict[str, Any] = {}
    mcp_server_holder: dict[str, Any] = {}

    async def _agent_turn(**kwargs: Any) -> AgyTurnResult:
        prompt: str = kwargs["prompt"]
        on_event = kwargs["on_event"]
        turn_token = _extract_turn_token(prompt)
        att_paths = _extract_attachment_paths(prompt)
        observed["turn_token"] = turn_token
        observed["att_paths"] = att_paths

        assert len(att_paths) == 1
        staged_path = Path(att_paths[0])
        assert staged_path.is_file()
        assert staged_path.read_bytes() == png_bytes
        assert staged_path.resolve().is_relative_to(test_settings.resolved_media_dir.resolve())

        if on_event is not None:
            await on_event(
                AgyStreamEvent(event_type="tool_call", text="upload_image_to_doc")
            )

        async with MCPClient(mcp_server_holder["server"]) as mcp:
            # Verify path confinement refuses outside paths during the real turn
            outside_res = await mcp.call_tool(
                "upload_image_to_doc",
                {
                    "target_or_alias": "diary",
                    "local_image_path": "/etc/hosts",
                    "turn_token": turn_token,
                },
            )
            assert outside_res.is_error is True

            upload_res = _extract_mcp_json(
                await mcp.call_tool(
                    "upload_image_to_doc",
                    {
                        "target_or_alias": "diary",
                        "local_image_path": str(staged_path),
                        "caption": "实验指标 **截图**",
                        "turn_token": turn_token,
                    },
                )
            )
            observed["upload_res"] = upload_res

        return AgyTurnResult(
            conversation_id="conv_e2e_img",
            status="SUCCESS",
            response=f"已上传图片到日记文档（block `{upload_res['image_block_id']}`）。",
            duration_seconds=0.4,
        )

    docs_service, _media, _pb, mcp_server, orchestrator, _runner = _build_real_stack(
        test_settings,
        fake_feishu_client,
        state_store,
        _agent_turn,
    )
    mcp_server_holder["server"] = mcp_server

    await orchestrator.start()
    try:
        msg = IncomingMessage(
            event_id="evt_e2e_img_1",
            message_id="om_img_e2e",
            chat_id="oc_e2e_img",
            chat_type="p2p",
            sender_open_id="ou_owner_1",
            msg_type="image",
            text="",
            raw_content={"image_key": "img_v3_chart"},
        )
        await orchestrator.handle_message(msg)
    finally:
        await orchestrator.stop()

    # 1. Image uploaded to FakeFeishuClient & linked into document blocks with caption
    upload_res = observed["upload_res"]
    assert upload_res["status"] == "ok"
    assert upload_res["document_id"] == "doxcnDiary123"
    assert upload_res["caption_block_id"] is not None
    assert len(fake_feishu_client.uploaded_media) == 1
    assert fake_feishu_client.uploaded_media[0]["image_block_id"] == upload_res["image_block_id"]
    assert fake_feishu_client.uploaded_media[0]["size"] == len(png_bytes)

    doc_content = docs_service.read_doc("diary")
    assert f"feishu-image://{upload_res['file_token']}" in doc_content.markdown
    assert "实验指标 **截图**" in doc_content.markdown

    # 2. Active turn token was cleaned up after turn ended (cannot be reused!)
    assert state_store.get_active_turn(observed["turn_token"]) is None

    # 3. Audit log recorded both rejected outside path and successful upload attributed to requester
    logs = state_store.list_recent_audit_logs(limit=10, chat_id="oc_e2e_img")
    assert any(
        entry.action == "upload_image_to_doc"
        and entry.status == "ok"
        and entry.actor_open_id == "ou_owner_1"
        and entry.target == "doxcnDiary123"
        for entry in logs
    )
    assert any(
        entry.action == "upload_image_to_doc" and entry.status == "rejected"
        for entry in logs
    )


async def test_e2e_mcp_append_markdown_to_wiki_doc(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    """MCP append_markdown resolves `weekly` Wiki alias (wiki/v2 -> obj_token) and appends Docx blocks."""
    mcp_server_holder: dict[str, Any] = {}
    observed: dict[str, Any] = {}

    async def _agent_turn(**kwargs: Any) -> AgyTurnResult:
        turn_token = _extract_turn_token(kwargs["prompt"])
        async with MCPClient(mcp_server_holder["server"]) as mcp:
            listed = _extract_mcp_json(await mcp.call_tool("list_docs", {}))
            assert any(d["alias"] == "weekly" for d in listed["docs"])

            resolved = _extract_mcp_json(
                await mcp.call_tool("resolve_doc", {"target_or_alias": "weekly"})
            )
            assert resolved["target_type"] == "wiki"
            assert resolved["token"] == "wikcnWeekly456"
            assert resolved["document_id"] == "doxcnWeekly789"

            appended = _extract_mcp_json(
                await mcp.call_tool(
                    "append_markdown",
                    {
                        "target_or_alias": "weekly",
                        "markdown": "## 本周完成\n\n- 打通 **MCP** 与 Wiki 写入\n- [x] 通过集成测试",
                        "turn_token": turn_token,
                    },
                )
            )
            observed["appended"] = appended

            after_read = _extract_mcp_json(
                await mcp.call_tool("read_doc", {"target_or_alias": "weekly"})
            )
            observed["after_read"] = after_read

        return AgyTurnResult(
            conversation_id="conv_e2e_wiki",
            status="SUCCESS",
            response="已成功追加到周报 Wiki 文档。",
            duration_seconds=0.3,
        )

    docs_service, _media, _pb, mcp_server, orchestrator, _runner = _build_real_stack(
        test_settings,
        fake_feishu_client,
        state_store,
        _agent_turn,
    )
    mcp_server_holder["server"] = mcp_server

    await orchestrator.start()
    try:
        await orchestrator.handle_message(
            IncomingMessage(
                event_id="evt_e2e_wiki_1",
                message_id="om_wiki_1",
                chat_id="oc_e2e_wiki",
                chat_type="p2p",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="请把本周进展追加到 weekly 周报里。",
                raw_content={"text": "请把本周进展追加到 weekly 周报里。"},
            )
        )
    finally:
        await orchestrator.stop()

    assert observed["appended"]["status"] == "ok"
    assert observed["appended"]["document_id"] == "doxcnWeekly789"
    assert observed["appended"]["created_count"] == 3

    md = docs_service.read_doc("weekly").markdown
    assert "## 本周完成" in md
    assert "- 打通 **MCP** 与 Wiki 写入" in md
    assert "- [x] 通过集成测试" in md
    assert md == observed["after_read"]["markdown"]

    logs = state_store.list_recent_audit_logs(limit=10, chat_id="oc_e2e_wiki")
    assert len(logs) == 1
    assert logs[0].action == "append_markdown"
    assert logs[0].actor_open_id == "ou_owner_1"
    assert logs[0].target == "doxcnWeekly789"
    assert logs[0].status == "ok"


def test_e2e_tiered_approval_replace_and_delete_via_ws_bridge_and_card_callback(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    """Full cross-thread E2E: WS message -> MCP propose replace & delete -> Approval Cards -> card click -> real Docx mutations & audit."""
    # Seed a second paragraph block so we can test BOTH replace_block and delete_blocks on `diary`
    fake_feishu_client.create_block_children(
        "doxcnDiary123",
        "doxcnDiary123",
        [{"block_type": 2, "text": {"elements": [{"text_run": {"content": "待删除的草稿段落。"}}]}}],
        index=-1,
    )
    initial_blocks = fake_feishu_client.list_document_blocks("doxcnDiary123")
    draft_block_id = initial_blocks[-1]["block_id"]
    rev_before_turn = fake_feishu_client.get_document_meta("doxcnDiary123")["revision_id"]

    mcp_server_holder: dict[str, Any] = {}
    staged: dict[str, str] = {}
    turn_finished = threading.Event()

    async def _agent_turn(**kwargs: Any) -> AgyTurnResult:
        prompt: str = kwargs["prompt"]
        turn_token = _extract_turn_token(prompt)
        async with MCPClient(mcp_server_holder["server"]) as mcp:
            outline = _extract_mcp_json(
                await mcp.call_tool("get_doc_outline", {"target_or_alias": "diary"})
            )
            block_ids = [b["block_id"] for b in outline["blocks"]]
            assert "blk_p1" in block_ids
            assert draft_block_id in block_ids

            rep = _extract_mcp_json(
                await mcp.call_tool(
                    "propose_replace_block",
                    {
                        "target_or_alias": "diary",
                        "block_id": "blk_p1",
                        "new_markdown": "今天完成了 **飞书 Agent** 全链路集成验证。",
                        "turn_token": turn_token,
                        "reason": "更新为最新完成状态",
                    },
                )
            )
            assert rep["status"] == "pending_approval"
            staged["replace_id"] = rep["approval_id"]

            dele = _extract_mcp_json(
                await mcp.call_tool(
                    "propose_delete_blocks",
                    {
                        "target_or_alias": "diary",
                        "block_ids": [draft_block_id],
                        "turn_token": turn_token,
                        "reason": "清理旧草稿",
                    },
                )
            )
            assert dele["status"] == "pending_approval"
            staged["delete_id"] = dele["approval_id"]

        return AgyTurnResult(
            conversation_id="conv_e2e_apr",
            status="SUCCESS",
            response=(
                f"已提交两项修改审批（`{staged['replace_id']}` 和 `{staged['delete_id']}`），"
                "尚未修改文档，请在飞书审批卡片中点击确认。"
            ),
            duration_seconds=0.5,
        )

    docs_service, _media, _pb, mcp_server, orchestrator, _runner = _build_real_stack(
        test_settings,
        fake_feishu_client,
        state_store,
        _agent_turn,
    )
    mcp_server_holder["server"] = mcp_server

    # Run orchestrator on a dedicated asyncio thread, matching `cli.py:cmd_run`
    orch_loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_orch_thread() -> None:
        asyncio.set_event_loop(orch_loop)
        orch_loop.run_until_complete(orchestrator.start())
        orch_loop.call_soon(ready.set)
        try:
            orch_loop.run_forever()
        finally:
            orch_loop.close()

    thread = threading.Thread(target=_run_orch_thread, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)

    ws_bridge = FeishuWSBridge(
        settings=test_settings,
        on_message=orchestrator.submit_message_threadsafe,
        on_card_action=orchestrator.handle_card_action_sync,
    )

    try:
        # 1. Simulate incoming Feishu WS message event
        raw_im_event = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_e2e_apr_1"),
            event=SimpleNamespace(
                sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_owner_1")),
                message=SimpleNamespace(
                    message_id="om_e2e_apr_1",
                    chat_id="oc_e2e_apr",
                    chat_type="p2p",
                    message_type="text",
                    content=json.dumps({"text": "请把日记第一段改成完成状态，并删掉草稿段落。"}),
                    mentions=[],
                ),
            ),
        )
        ws_bridge._handle_im_message(raw_im_event)  # type: ignore[arg-type]

        # Wait for the turn + consolidated batch approval card to be dispatched
        deadline = time.monotonic() + 5.0
        while len(fake_feishu_client.sent_messages) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        turn_finished.set()
        assert len(fake_feishu_client.sent_messages) == 2

        # 2. Verify document is STILL UNMUTATED prior to approval!
        assert fake_feishu_client.get_document_meta("doxcnDiary123")["revision_id"] == rev_before_turn
        before_md = docs_service.read_doc("diary").markdown
        assert "今天开始搭建飞书 Agent。" in before_md
        assert "待删除的草稿段落。" in before_md

        # Verify both approval cards carry Schema 2.0 callback buttons and stored card_message_ids
        rep_id = staged["replace_id"]
        del_id = staged["delete_id"]
        rep_apr = state_store.get_pending_approval(rep_id)
        del_apr = state_store.get_pending_approval(del_id)
        assert rep_apr is not None and rep_apr.status == "pending" and rep_apr.card_message_id
        assert del_apr is not None and del_apr.status == "pending" and del_apr.card_message_id

        # 3. Unauthorized actor clicking Approve is blocked cleanly
        unauth_cb = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_cb_unauth"),
            event=SimpleNamespace(
                operator=SimpleNamespace(open_id="ou_intruder"),
                context=SimpleNamespace(
                    open_message_id=rep_apr.card_message_id,
                    open_chat_id="oc_e2e_apr",
                ),
                action=SimpleNamespace(value={"action": "approve", "approval_id": rep_id}),
            ),
        )
        unauth_resp = ws_bridge._handle_card_action(unauth_cb)  # type: ignore[arg-type]
        assert unauth_resp.toast is not None and unauth_resp.toast.type == "error"
        assert fake_feishu_client.get_document_meta("doxcnDiary123")["revision_id"] == rev_before_turn

        # 4. Owner clicks Approve on replace_block via FeishuWSBridge -> handle_card_action_sync
        rep_cb = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_cb_rep_1"),
            event=SimpleNamespace(
                operator=SimpleNamespace(open_id="ou_owner_1"),
                context=SimpleNamespace(
                    open_message_id=rep_apr.card_message_id,
                    open_chat_id="oc_e2e_apr",
                ),
                action=SimpleNamespace(value={"action": "approve", "approval_id": rep_id}),
            ),
        )
        rep_resp = ws_bridge._handle_card_action(rep_cb)  # type: ignore[arg-type]
        assert rep_resp.toast is not None and rep_resp.toast.type == "success"
        assert rep_resp.card is not None and rep_resp.card.type == "raw"
        # Verify lark SDK JSON marshaling succeeds cleanly
        rep_wire = json.loads(lark.JSON.marshal(rep_resp))
        assert "✅ 已执行" in rep_wire["card"]["data"]["header"]["title"]["content"]

        # Verify FakeFeishuClient actually mutated blk_p1 AND updated the approval card in-place
        assert "今天完成了 **飞书 Agent** 全链路集成验证。" in docs_service.read_doc("diary").markdown
        assert any(
            u["message_id"] == rep_apr.card_message_id
            and "✅ 已执行" in u["card"]["header"]["title"]["content"]
            for u in fake_feishu_client.updated_cards
        )

        # Duplicate click is safely rejected without re-executing
        dup_resp = ws_bridge._handle_card_action(rep_cb)  # type: ignore[arg-type]
        assert dup_resp.toast is not None and dup_resp.toast.type == "warning"

        # 5. Owner clicks Approve on delete_blocks via handle_card_action_sync
        del_resp = orchestrator.handle_card_action_sync(
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id=del_apr.card_message_id,
                chat_id="oc_e2e_apr",
                action_value={"action": "approve", "approval_id": del_id},
            )
        )
        assert del_resp["toast"]["type"] == "success"
        assert "✅ 已执行" in del_resp["card"]["data"]["header"]["title"]["content"]

        # Verify draft block is actually deleted from FakeFeishuClient while heading & replaced p1 stay
        final_blocks = fake_feishu_client.list_document_blocks("doxcnDiary123")
        final_ids = {b["block_id"] for b in final_blocks}
        assert draft_block_id not in final_ids
        assert {"doxcnDiary123", "blk_h1", "blk_p1"} == final_ids
        final_md = docs_service.read_doc("diary").markdown
        assert "待删除的草稿段落。" not in final_md
        assert "今天完成了 **飞书 Agent** 全链路集成验证。" in final_md

        # Approval card updated in-place
        assert any(
            u["message_id"] == del_apr.card_message_id
            and "✅ 已执行" in u["card"]["header"]["title"]["content"]
            for u in fake_feishu_client.updated_cards
        )

        # 6. Verify MCP `check_approval_status` and SQLite audit logs reflect complete trail
        async def _verify_mcp_statuses() -> tuple[dict[str, Any], dict[str, Any]]:
            async with MCPClient(mcp_server) as mcp:
                s1 = _extract_mcp_json(
                    await mcp.call_tool("check_approval_status", {"approval_id": rep_id})
                )
                s2 = _extract_mcp_json(
                    await mcp.call_tool("check_approval_status", {"approval_id": del_id})
                )
                return s1, s2

        s1, s2 = asyncio.run(_verify_mcp_statuses())
        assert s1["status"] == "executed"
        assert s2["status"] == "executed"

        logs = state_store.list_recent_audit_logs(limit=20, chat_id="oc_e2e_apr")
        actions_statuses = {(entry.action, entry.status) for entry in logs}
        assert ("propose_replace_block", "pending") in actions_statuses
        assert ("propose_delete_blocks", "pending") in actions_statuses
        assert ("execute_replace_block", "executed") in actions_statuses
        assert ("execute_delete_blocks", "executed") in actions_statuses
    finally:
        fut = asyncio.run_coroutine_threadsafe(orchestrator.stop(), orch_loop)
        fut.result(timeout=5.0)
        orch_loop.call_soon_threadsafe(orch_loop.stop)
        thread.join(timeout=5.0)


async def test_e2e_restrict_writes_and_stale_approval_fail_closed(
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: FakeFeishuClient,
) -> None:
    """Verify restrict_writes_to_configured across MCP+DocService and stale-approval fail-closed."""
    fake_feishu_client.seed_document(
        "doxcnUnlisted999",
        title="Unlisted External Doc",
        blocks=[
            {
                "block_id": "blk_ext",
                "block_type": 2,
                "text": {"elements": [{"text_run": {"content": "Read-only external"}}]},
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

    mcp_server_holder: dict[str, Any] = {}
    staged_id: list[str] = []

    async def _agent_turn(**kwargs: Any) -> AgyTurnResult:
        turn_token = _extract_turn_token(kwargs["prompt"])
        async with MCPClient(mcp_server_holder["server"]) as mcp:
            # Reading unconfigured doc is allowed
            ext_read = _extract_mcp_json(
                await mcp.call_tool("read_doc", {"target_or_alias": "doxcnUnlisted999"})
            )
            assert ext_read["title"] == "Unlisted External Doc"

            # Direct write & high-risk proposal on unconfigured doc are blocked
            blocked_append = await mcp.call_tool(
                "append_markdown",
                {
                    "target_or_alias": "doxcnUnlisted999",
                    "markdown": "unauthorized write",
                    "turn_token": turn_token,
                },
            )
            assert blocked_append.is_error is True

            blocked_propose = await mcp.call_tool(
                "propose_replace_block",
                {
                    "target_or_alias": "doxcnUnlisted999",
                    "block_id": "blk_ext",
                    "new_markdown": "unauthorized replace",
                    "turn_token": turn_token,
                },
            )
            assert blocked_propose.is_error is True

            # Proposal on configured `diary` succeeds
            ok_propose = _extract_mcp_json(
                await mcp.call_tool(
                    "propose_replace_block",
                    {
                        "target_or_alias": "diary",
                        "block_id": "blk_p1",
                        "new_markdown": "基于旧文本的修改",
                        "turn_token": turn_token,
                    },
                )
            )
            staged_id.append(ok_propose["approval_id"])

        return AgyTurnResult(conversation_id="conv_sec", status="SUCCESS", response="Done.")

    docs_service, _media, _pb, mcp_server, orchestrator, _runner = _build_real_stack(
        restricted_settings,
        fake_feishu_client,
        state_store,
        _agent_turn,
    )
    mcp_server_holder["server"] = mcp_server

    await orchestrator.start()
    try:
        await orchestrator.handle_message(
            IncomingMessage(
                event_id="evt_sec_1",
                message_id="om_sec_1",
                chat_id="oc_sec_1",
                chat_type="p2p",
                sender_open_id="ou_owner_1",
                msg_type="text",
                text="检查写入策略",
                raw_content={"text": "检查写入策略"},
            )
        )
        assert len(staged_id) == 1
        apr_id = staged_id[0]

        # Simulate concurrent external edit to blk_p1 before user confirms
        fake_feishu_client.update_block_text(
            "doxcnDiary123",
            "blk_p1",
            [{"text_run": {"content": "外部协作者刚刚修改了这一段。"}}],
        )

        # User confirms -> must fail closed due to stale expected_before_text!
        resolved = await orchestrator.resolve_approval(apr_id, "ou_owner_1", "approve")
        assert resolved.status == "failed"
        assert resolved.result_message is not None and "Stale approval" in resolved.result_message
        assert "外部协作者刚刚修改了这一段。" in docs_service.read_doc("diary").markdown
    finally:
        await orchestrator.stop()


def test_cli_live_commands_help_doctor_and_install_mcp_dry_run(tmp_path: Path) -> None:
    """Verify real CLI subprocesses: `--help`, `doctor`, and `install-mcp --dry-run`."""
    repo_root = Path(__file__).resolve().parents[1]
    feishu_agent_bin = Path(sys.executable).parent / "feishu-agent"
    assert feishu_agent_bin.is_file(), f"feishu-agent script not found at {feishu_agent_bin}"

    # 1. --help
    help_proc = subprocess.run(
        [str(feishu_agent_bin), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert help_proc.returncode == 0
    for subcmd in (
        "init-config",
        "doctor",
        "handshake",
        "install-mcp",
        "uninstall-mcp",
        "mcp-server",
        "run",
    ):
        assert subcmd in help_proc.stdout

    # 2. doctor against a copy of config.example.yaml (isolating db_path to tmp_path)
    example_yaml = (repo_root / "config.example.yaml").read_text(encoding="utf-8")
    tmp_cfg = tmp_path / "config.example.yaml"
    tmp_cfg.write_text(
        example_yaml.replace("./data/feishu_agent.db", str(tmp_path / "doctor.db")),
        encoding="utf-8",
    )
    doctor_proc = subprocess.run(
        [str(feishu_agent_bin), "doctor", "--config", str(tmp_cfg)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    # Without real .env secrets, doctor exits 1 and reports FAIL on Feishu secrets, PASS on Python/Config/SQLite
    assert doctor_proc.returncode in (0, 1)
    assert "Config YAML" in doctor_proc.stdout
    assert "PASS" in doctor_proc.stdout
    assert "SQLite DB" in doctor_proc.stdout
    assert "Summary:" in doctor_proc.stdout

    # 3. install-mcp --config config.example.yaml --dry-run (default singleton Streamable HTTP)
    install_proc = subprocess.run(
        [
            str(feishu_agent_bin),
            "install-mcp",
            "--config",
            str(repo_root / "config.example.yaml"),
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert install_proc.returncode == 0
    assert "[dry-run]" in install_proc.stdout
    assert "agy mcp add --type http feishu-docs http://127.0.0.1:8766/mcp" in install_proc.stdout

    # 3b. install-mcp --transport stdio --dry-run (legacy per-session stdio fallback)
    install_stdio_proc = subprocess.run(
        [
            str(feishu_agent_bin),
            "install-mcp",
            "--config",
            str(repo_root / "config.example.yaml"),
            "--transport",
            "stdio",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert install_stdio_proc.returncode == 0
    assert "[dry-run]" in install_stdio_proc.stdout
    assert "agy mcp add --env" in install_stdio_proc.stdout
    assert (
        f"FEISHU_AGENT_CONFIG={(repo_root / 'config.example.yaml').resolve()}"
        in install_stdio_proc.stdout
    )
    assert install_stdio_proc.stdout.index("--env") < install_stdio_proc.stdout.index("feishu-docs")
    assert "mcp-server" in install_stdio_proc.stdout
