"""Unit tests for Antigravity `/swarm` inspection, graph PNG rendering, cards, commands, and orchestrator."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from feishu_agent.agy.runner import parse_stream_json_line
from feishu_agent.agy.swarm import (
    SwarmInspectorService,
    SwarmPost,
    extract_board_mentions,
    format_post_summary,
    render_live_swarm_section,
)
from feishu_agent.agy.swarm_graph import render_swarm_graph_png
from feishu_agent.bridge.commands import SlashCommandHandler
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAgentError
from feishu_agent.feishu.cards import (
    build_help_card,
    build_result_card,
    build_streaming_card,
    build_swarm_board_card,
    build_swarm_list_card,
    build_swarm_posts_card,
    build_thinking_card,
)
from feishu_agent.models import AgyStreamEvent, AgyTurnResult, CardActionEvent, IncomingMessage
from feishu_agent.storage.store import StateStore


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _ScriptedRunner:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
        allow_slash_commands: bool = False,
    ) -> AgyTurnResult:
        call = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
            "binary": binary,
            "on_event": on_event,
            "cancel_event": cancel_event,
            "allow_slash_commands": allow_slash_commands,
        }
        self.calls.append(call)
        return await self._handler(**call)


def _seed_swarm(
    app_data_dir: Path,
    swarm_id: str,
    *,
    title: str = "Demo Parallel Swarm",
    members: dict[str, dict[str, Any]] | None = None,
    plan: dict[str, Any] | None = None,
    posts: list[dict[str, Any]] | None = None,
) -> Path:
    sdir = app_data_dir / "brain" / swarm_id / ".system_generated" / "swarm"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "swarm.json").write_text(
        json.dumps(
            {
                "version": 1,
                "backend": "local",
                "swarm_id": swarm_id,
                "created_at": "2026-12-19T02:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    default_members = members if members is not None else {
        "coordinator": {
            "conversation_id": swarm_id,
            "role": "coordinator",
            "phase": "RUNNING",
            "wake_mode": "mentions",
            "killed": False,
            "applied_model": "gemini-4-neon-xhigh",
            "workspace_mode": "inherit",
        },
        "backend": {
            "conversation_id": "11111111-1111-1111-1111-111111111111",
            "role": "worker",
            "phase": "RUNNING",
            "wake_mode": "working",
            "killed": False,
            "applied_model": "gemini-4-neon-xhigh",
            "workspace_mode": "share",
        },
        "verifier": {
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "role": "worker",
            "phase": "RUNNING",
            "wake_mode": "mentions",
            "killed": False,
            "applied_model": "gemini-4-carbon-high",
            "workspace_mode": "inherit",
        },
        "monitor": {
            "conversation_id": "33333333-3333-3333-3333-333333333333",
            "role": "worker",
            "phase": "RUNNING",
            "wake_mode": "anything",
            "killed": False,
            "applied_model": "gemini-4-hydrogen-low",
            "workspace_mode": "inherit",
        },
    }
    (sdir / "members.json").write_text(
        json.dumps({"title": title, "members": default_members}, ensure_ascii=False),
        encoding="utf-8",
    )
    if plan is not None:
        (sdir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    default_posts = posts if posts is not None else [
        {
            "seq": 1,
            "agent": "coordinator",
            "text": "@backend Implement API endpoints and notify @verifier when ready.",
            "time": "2026-12-19 10:01:00",
            "kind": "brief",
        },
        {
            "seq": 2,
            "agent": "coordinator",
            "text": "@verifier Review @backend diff and run pytest.",
            "time": "2026-12-19 10:01:02",
            "kind": "brief",
        },
        {
            "seq": 3,
            "agent": "backend",
            "text": "@verifier @coordinator [done] Implemented API and unit tests.",
            "time": "2026-12-19 10:03:10",
        },
        {
            "seq": 4,
            "agent": "verifier",
            "text": "@coordinator [done] All 42 tests passed with zero lint issues.",
            "time": "2026-12-19 10:04:00",
        },
    ]
    with (sdir / "board.jsonl").open("w", encoding="utf-8") as fh:
        for post in default_posts:
            fh.write(json.dumps(post, ensure_ascii=False) + "\n")
    return sdir


def _with_app_data(
    settings: Settings,
    app_data_dir: Path,
    *,
    swarm_use_acp: bool | None = None,
    **feishu_overrides: Any,
) -> Settings:
    feishu_updates = {"require_group_mention": False, **feishu_overrides}
    updates: dict[str, Any] = {
        "feishu": settings.feishu.model_copy(update=feishu_updates),
        "conversations": settings.conversations.model_copy(
            update={"app_data_dirs": [str(app_data_dir)]}
        ),
    }
    if swarm_use_acp is not None:
        updates["agy"] = settings.agy.model_copy(update={"swarm_use_acp": swarm_use_acp})
    return settings.model_copy(update=updates)


def _make_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_swarm_1",
    chat_type: str = "group",
    sender_open_id: str = "ou_owner_1",
    root_id: str | None = "om_swarm_root",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,  # type: ignore[arg-type]
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
        root_id=root_id,
    )


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content", ""))
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _card_buttons(card: dict[str, Any]) -> list[dict[str, Any]]:
    btns: list[dict[str, Any]] = []
    for el in card.get("body", {}).get("elements", []):
        if el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for sub in col.get("elements", []):
                    if sub.get("tag") == "button":
                        btns.append(sub)
    return btns


# ======================================================================
# 1. Inspector & Graph Mention Parsing
# ======================================================================
def test_swarm_inspector_parses_members_plan_edges_and_prefix_resolution(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    sid1 = "aaaa1111-1111-1111-1111-111111111111"
    sid2 = "aaaa2222-2222-2222-2222-222222222222"
    _seed_swarm(
        app_dir,
        sid1,
        title="Build Swarm Support",
        plan={
            "goal": {"title": "Ship /swarm in Feishu", "line": "Add live board + PNG graph."},
            "tasks": {"backend": "Implement swarm inspector", "verifier": "Run pytest & ruff"},
            "threads": [
                {"id": "t1", "title": "Core Engine", "goal": "Parse swarm files", "tasks": ["backend", "verifier"]}
            ],
        },
    )
    _seed_swarm(app_dir, sid2, title="Another Swarm", posts=[])

    settings = _with_app_data(test_settings, app_dir)
    insp = SwarmInspectorService(settings)

    listed = insp.list_swarms(limit=10)
    assert len(listed) == 2
    assert insp.has_swarm(sid1) is True
    assert insp.has_swarm("deadbeef-0000-0000-0000-000000000000") is False

    # Ambiguous prefix raises friendly error
    with pytest.raises(FeishuAgentError, match="匹配到多个"):
        insp.inspect_swarm("aaaa")

    # Unique prefix resolves cleanly
    snap = insp.inspect_swarm("aaaa1111")
    assert snap is not None
    assert snap.title == "Build Swarm Support"
    assert snap.status == "active"  # backend wake_mode == "working"
    assert snap.working_count == 1
    assert snap.goal_title == "Ship /swarm in Feishu"
    assert len(snap.threads) == 1
    assert snap.total_posts == 4

    # Directed edges extracted cleanly
    edge_map = {(e.source, e.target): (e.count, e.kind) for e in snap.edges}
    assert edge_map[("coordinator", "backend")] == (2, "dispatch")
    assert edge_map[("backend", "verifier")] == (1, "peer")
    assert edge_map[("verifier", "coordinator")] == (1, "report")

    # Live section renders threads, models, status & clean latest posts
    live_md = render_live_swarm_section(snap)
    assert "Build Swarm Support" in live_md
    assert "Core Engine" in live_md
    assert "neon-xhigh" in live_md
    assert "@backend" in live_md
    assert "[share]" in live_md
    assert "#4" in live_md
    assert "→ `@coordinator`：[done] All 42 tests passed" in live_md

    # Redundant leading @mentions are stripped cleanly without producing empty text
    assert (
        format_post_summary(
            SwarmPost(
                seq=1,
                agent="coordinator",
                text="@auditor Audit codebase",
                mentions=["auditor"],
                summary="@auditor Audit codebase",
            )
        )
        == "Audit codebase"
    )
    assert (
        format_post_summary(
            SwarmPost(
                seq=2,
                agent="coordinator",
                text="@auditor",
                mentions=["auditor"],
                summary="@auditor",
            )
        )
        == "@auditor"
    )


def test_extract_board_mentions_ignores_code_blocks_and_handles_at_all() -> None:
    valid = {"coordinator", "alpha", "beta"}
    text = (
        "Checking `@beta` inline and\n```python\n@alpha = 1\n```\n"
        "Actually notifying @alpha now."
    )
    assert extract_board_mentions(text, valid, author="coordinator") == ["alpha"]
    assert extract_board_mentions("@all wrap up please", valid, author="coordinator") == [
        "alpha",
        "beta",
    ]


def test_swarm_status_completed_when_coordinator_posts_done_followed_by_worker_done(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    sid = "cccc1111-1111-1111-1111-111111111111"
    _seed_swarm(
        app_dir,
        sid,
        members={
            "coordinator": {"role": "coordinator", "phase": "RUNNING", "wake_mode": "mentions", "killed": False},
            "worker-a": {"role": "worker", "phase": "RUNNING", "wake_mode": "mentions", "killed": False},
        },
        posts=[
            {"seq": 1, "agent": "coordinator", "text": "@worker-a do task", "kind": "brief"},
            {"seq": 2, "agent": "coordinator", "text": "[done] Shipped everything."},
            {"seq": 3, "agent": "worker-a", "text": "[done] Final deliverables archived."},
        ],
    )
    snap = SwarmInspectorService(_with_app_data(test_settings, app_dir)).inspect_swarm(sid)
    assert snap is not None
    assert snap.status == "completed"


# ======================================================================
# 2. High-DPI PNG Graph Renderer (Normal, Empty, Dense 16-Member)
# ======================================================================
def test_render_swarm_graph_png_produces_valid_images_across_sizes(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    # 1) Normal 4-member swarm with threads
    sid_norm = "1111aaaa-1111-1111-1111-111111111111"
    _seed_swarm(
        app_dir,
        sid_norm,
        title="中文 Swarm 分布式图测试",
        plan={
            "goal": {"title": "核心目标", "line": "验证中文字体与贝塞尔连线渲染"},
            "tasks": {"backend": "后端服务", "verifier": "回归验收"},
            "threads": [{"id": "t1", "title": "开发与验证", "tasks": ["backend", "verifier"]}],
        },
    )
    # 2) Dense 16-member swarm (tests 12-node cap + archival note)
    sid_dense = "2222bbbb-2222-2222-2222-222222222222"
    dense_members: dict[str, dict[str, Any]] = {
        "coordinator": {"role": "coordinator", "phase": "RUNNING", "wake_mode": "mentions", "killed": False}
    }
    dense_posts: list[dict[str, Any]] = []
    for i in range(1, 16):
        w = f"worker-long-name-{i}"
        dense_members[w] = {
            "role": "worker",
            "phase": "KILLED" if i > 4 else "RUNNING",
            "wake_mode": "working" if i == 1 else "mentions",
            "killed": i > 4,
            "applied_model": "gemini-4-neon-xhigh",
        }
        dense_posts.append({"seq": i, "agent": "coordinator", "text": f"@{w} task {i}", "kind": "brief"})
    _seed_swarm(app_dir, sid_dense, title="Large 16-Member Swarm", members=dense_members, posts=dense_posts)
    # 3) Empty swarm
    sid_empty = "3333cccc-3333-3333-3333-333333333333"
    _seed_swarm(app_dir, sid_empty, title="Empty Swarm", members={}, posts=[])

    insp = SwarmInspectorService(_with_app_data(test_settings, app_dir))
    for sid in (sid_norm, sid_dense, sid_empty):
        snap = insp.inspect_swarm(sid)
        assert snap is not None
        png = render_swarm_graph_png(snap)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(io.BytesIO(png)) as im:
            assert im.size[0] == 1280
            assert im.size[1] >= 700


# ======================================================================
# 3. Cards, Runner Tool Formatting & Subcommand Classification
# ======================================================================
def test_swarm_cards_runner_tool_summary_and_subcommand_classifier(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    # Runner parses swarm/read_board/post_message parameters cleanly
    ev_add = parse_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 2,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "swarm",
                    "tool_info": {
                        "name": "swarm",
                        "parameters": {"action": "add", "name": "api-worker", "workspace": "share"},
                    },
                },
            }
        )
    )
    assert ev_add is not None
    assert "新增成员 @api-worker [share]" in ev_add.text

    ev_board = parse_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 5,
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "read_board",
                    "tool_info": {"name": "read_board", "parameters": {"since": 4}},
                },
            }
        )
    )
    assert ev_board is not None
    assert "since #4" in ev_board.text

    # Subcommand vs task classification avoids false positives on English task prompts
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", []) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarms", ["monitor"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["board"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["board", "88fd75fe"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["graph", "88fd75fe"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["posts", "88fd75fe", "10"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["list"]) is True
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["给三个模块并行补单测"]) is False
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["board", "layout", "refactor"]) is False
    assert SlashCommandHandler.is_swarm_inspect_subcommand("/swarm", ["graph", "algorithms", "benchmark"]) is False

    # Cards structure
    app_dir = tmp_path / "antigravity-cli"
    sid = "5555eeee-5555-5555-5555-555555555555"
    _seed_swarm(app_dir, sid, title="Card Check Swarm")
    insp = SwarmInspectorService(_with_app_data(test_settings, app_dir))
    snap = insp.inspect_swarm(sid)
    assert snap is not None

    list_card = build_swarm_list_card(insp.list_swarms(), current_conversation_id=sid)
    assert "当前会话" in _card_md(list_card)

    board_card = build_swarm_board_card(
        snap,
        chat_id="oc_1",
        reply_to_message_id="om_1",
        reply_in_thread=True,
        auto_refreshing=True,
    )
    assert board_card["schema"] == "2.0"
    board_btns = _card_buttons(board_card)
    assert [b["behaviors"][0]["value"]["action"] for b in board_btns] == ["swarm_graph"]
    assert board_btns[0]["width"] == "fill"
    assert board_btns[0]["type"] == "default"
    assert "🔄 自动刷新中" in _card_md(board_card)

    static_board = build_swarm_board_card(snap, chat_id="oc_1", auto_refreshing=False)
    assert "🔄 自动刷新中" not in _card_md(static_board)

    posts_card = build_swarm_posts_card(snap, limit=10, chat_id="oc_1")
    assert "#4" in _card_md(posts_card)

    thinking_swarm = build_thinking_card("demo", "", "/swarm test", is_swarm=True)
    assert thinking_swarm["header"]["title"]["content"] == "🐝 Swarm 正在启动..."

    stream_card = build_streaming_card(
        "demo",
        "",
        "主对话正在汇总关键进展…",
        progress_lines=["- 🔄 **🔧 执行命令**：`pytest`"],
        swarm_section=render_live_swarm_section(snap),
        swarm_snapshot=snap,
        swarm_id=sid,
        swarm_chat_id="oc_1",
        swarm_reply_to="om_1",
        swarm_in_thread=True,
        elapsed_seconds=125.0,
        updated_at_clock="13:48:05",
    )
    assert stream_card["header"]["title"]["content"] == "🐝 Swarm 分布式协同中..."
    assert stream_card["header"]["subtitle"]["content"] == "已耗时 2m 05s · 更新于 13:48:05"
    stream_md = _card_md(stream_card)
    assert "💬 主对话回复" in stream_md
    assert stream_md.index("💬 主对话回复") < stream_md.index("**执行进度**") < stream_md.index("Card Check Swarm")
    assert "更新于 `13:48:05`" in stream_md
    stream_panels = [el for el in stream_card["body"]["elements"] if el.get("tag") == "collapsible_panel"]
    assert len(stream_panels) >= 2
    assert all(p["expanded"] is False for p in stream_panels)
    assert any("@backend" in p["header"]["title"]["content"] for p in stream_panels)
    assert stream_panels[0]["header"]["icon"]["token"] == "down-small-ccm_outlined"
    stream_btns = _card_buttons(stream_card)
    assert [b["behaviors"][0]["value"]["action"] for b in stream_btns] == ["swarm_graph"]
    assert stream_btns[0]["width"] == "fill"
    assert stream_btns[0]["type"] == "default"
    col_sets = [el for el in stream_card["body"]["elements"] if el.get("tag") == "column_set"]
    assert len(col_sets) == 1
    assert col_sets[0]["flex_mode"] == "none"

    res_card = build_result_card("demo", "", "done", swarm_id=sid, swarm_snapshot=snap, swarm_chat_id="oc_1")
    assert res_card["header"]["title"]["content"] == "✅ Swarm 协作回复"
    res_btns = _card_buttons(res_card)
    res_actions = [b["behaviors"][0]["value"]["action"] for b in res_btns]
    assert res_actions == ["swarm_open_board", "swarm_graph"]
    assert res_btns[0]["text"]["content"] == "📋 查看看板"
    assert all(b["type"] == "default" for b in res_btns)
    res_panels = [el for el in res_card["body"]["elements"] if el.get("tag") == "collapsible_panel"]
    assert len(res_panels) >= 2
    assert all(p["expanded"] is False for p in res_panels)

    assert "/swarm" in _card_md(build_help_card())


# ======================================================================
# 4. Orchestrator E2E: Native `/swarm <task>`, Live Streaming, Auto Graph, OOB & Buttons
# ======================================================================
async def test_orchestrator_native_swarm_launch_streams_live_board_and_auto_sends_graph(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    swarm_conv_id = "9999aaaa-1111-2222-3333-444455556666"
    turn_started = asyncio.Event()
    release_turn = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        # Simulate agy creating `.system_generated/swarm/` mid-turn
        _seed_swarm(app_dir, swarm_conv_id, title="Live Feishu Swarm")
        await kwargs["on_event"](AgyStreamEvent(event_type="init", conversation_id=swarm_conv_id))
        await kwargs["on_event"](
            AgyStreamEvent(
                event_type="tool_call",
                conversation_id=swarm_conv_id,
                text="swarm: 新增成员 @backend",
                step_type="tool",
                state="ACTIVE",
                raw={"step_update": {"step_index": 2, "tool_name": "swarm"}},
            )
        )
        turn_started.set()
        await asyncio.wait_for(release_turn.wait(), timeout=5.0)
        return AgyTurnResult(
            conversation_id=swarm_conv_id,
            status="SUCCESS",
            response="Swarm 全部成员已验收完成！",
            duration_seconds=12.0,
        )

    settings = _with_app_data(
        test_settings,
        app_dir,
        swarm_use_acp=False,
        swarm_auto_graph=True,
        completion_notify_mode="new_card",
        recall_progress_card=True,
        notify_min_seconds=6.0,
    )
    runner = _ScriptedRunner(_handler)
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        task = asyncio.create_task(
            orch.handle_message(
                _make_msg(
                    "/swarm 并行重构后端和单测\n完成后交叉验证",
                    event_id="ev_sw1",
                    message_id="om_sw1",
                )
            )
        )
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)

        # Initial thinking card showed Swarm launching state
        assert (
            fake_feishu_client.sent_messages[0]["card"]["header"]["title"]["content"]
            == "🐝 Swarm 正在启动..."
        )

        # Streaming card showed live distributed Swarm Roster AND single `📊 显示协作图` button!
        live_updates = [
            u["card"]
            for u in fake_feishu_client.updated_cards
            if u["card"].get("header", {}).get("title", {}).get("content") == "🐝 Swarm 分布式协同中..."
            and "@backend" in _card_md(u["card"])
        ]
        assert live_updates
        live_btns = _card_buttons(live_updates[-1])
        assert [b["behaviors"][0]["value"]["action"] for b in live_btns] == ["swarm_graph"]
        assert live_btns[0]["text"]["content"] == "📊 显示协作图"
        live_graph_val = live_btns[0]["behaviors"][0]["value"]
        # Legacy `swarm_refresh` callback value (backward compatibility for older cards in chat history)
        live_refresh_val = {**live_graph_val, "action": "swarm_refresh", "live_streaming": True}

        # Clicking `🔄 刷新看板` on the live streaming card flushes in-place without flickering to a static board card!
        updates_before_click = len(fake_feishu_client.updated_cards)
        live_ref_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_live_card",
                chat_id="oc_swarm_1",
                action_value=live_refresh_val,
            ),
        )
        assert live_ref_resp["toast"]["type"] == "success"
        assert "card" not in live_ref_resp
        assert len(fake_feishu_client.updated_cards) > updates_before_click

        # Clicking `📊 显示协作图` right from the live streaming card sends a live PNG into the thread mid-run!
        live_graph_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_live_card",
                chat_id="oc_swarm_1",
                action_value=live_graph_val,
            ),
        )
        assert live_graph_resp["toast"]["type"] == "info"
        await asyncio.sleep(0.25)
        mid_run_imgs = [m for m in fake_feishu_client.sent_messages if m.get("kind") == "image"]
        assert len(mid_run_imgs) == 1
        assert mid_run_imgs[0]["reply_in_thread"] is True

        # Out-of-band `/swarm board` still works while the swarm turn is running
        await asyncio.wait_for(
            orch.handle_message(_make_msg("/swarm board", event_id="ev_sw_oob", message_id="om_sw_oob")),
            timeout=1.5,
        )
        oob_board = fake_feishu_client.sent_messages[-1]["card"]
        assert "Live Feishu Swarm" in oob_board["header"]["title"]["content"]
        assert "@backend" in _card_md(oob_board)

        # Finish the swarm turn
        release_turn.set()
        await asyncio.wait_for(task, timeout=5.0)

        # Verify agy received raw `/swarm ...` prompt with allow_slash_commands=True
        assert len(runner.calls) == 1
        assert runner.calls[0]["prompt"] == "/swarm 并行重构后端和单测\n完成后交叉验证"
        assert runner.calls[0]["allow_slash_commands"] is True

        # Verify final result card carries Swarm action buttons
        res_cards = [
            m["card"]
            for m in fake_feishu_client.sent_messages
            if m.get("card", {}).get("header", {}).get("title", {}).get("content") == "✅ Swarm 协作回复"
        ]
        assert len(res_cards) == 1
        btn_actions = [b["behaviors"][0]["value"]["action"] for b in _card_buttons(res_cards[0])]
        assert btn_actions == ["swarm_open_board", "swarm_graph"]

        # Verify collaboration graph PNG was also auto-rendered on completion (1 mid-run + 1 auto on finish = 2)
        img_msgs = [m for m in fake_feishu_client.sent_messages if m.get("kind") == "image"]
        assert len(img_msgs) == 2
        assert img_msgs[-1]["reply_in_thread"] is True
        assert img_msgs[-1]["reply_to_message_id"] == "om_sw1"
        assert fake_feishu_client.uploaded_media[-1]["bytes"][:8] == b"\x89PNG\r\n\x1a\n"

        # Clicking the old live refresh button AFTER turn completion gracefully upgrades it into a board card
        post_ref_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_live_card",
                chat_id="oc_swarm_1",
                action_value=live_refresh_val,
            ),
        )
        assert post_ref_resp["toast"]["type"] == "success"
        assert "Live Feishu Swarm" in post_ref_resp["card"]["data"]["header"]["title"]["content"]
    finally:
        await orch.stop()


async def test_swarm_live_buttons_appear_immediately_before_swarm_json_exists(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    swarm_conv_id = "7777cccc-1111-2222-3333-444455556666"
    init_emitted = asyncio.Event()
    release_turn = asyncio.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        # Emit init BEFORE `.system_generated/swarm/swarm.json` is written on disk
        await kwargs["on_event"](AgyStreamEvent(event_type="init", conversation_id=swarm_conv_id))
        init_emitted.set()
        await asyncio.wait_for(release_turn.wait(), timeout=5.0)
        return AgyTurnResult(conversation_id=swarm_conv_id, status="SUCCESS", response="done")

    settings = _with_app_data(test_settings, app_dir, swarm_use_acp=False, swarm_auto_graph=False)
    orch = BridgeOrchestrator(
        settings, fake_feishu_client, _DummyDocsService(), _ScriptedRunner(_handler), state_store
    )
    await orch.start()
    try:
        task = asyncio.create_task(
            orch.handle_message(_make_msg("/swarm 初始化测试", event_id="ev_init1", message_id="om_init1"))
        )
        await asyncio.wait_for(init_emitted.wait(), timeout=2.0)

        # Even before swarm.json exists, streaming card immediately exposes the single graph button!
        assert fake_feishu_client.updated_cards
        init_card = fake_feishu_client.updated_cards[-1]["card"]
        assert init_card["header"]["title"]["content"] == "🐝 Swarm 分布式协同中..."
        assert "正在初始化中" in _card_md(init_card)
        btns = _card_buttons(init_card)
        assert [b["behaviors"][0]["value"]["action"] for b in btns] == ["swarm_graph"]
        graph_val = btns[0]["behaviors"][0]["value"]
        legacy_ref_val = {**graph_val, "action": "swarm_refresh", "live_streaming": True}

        # Clicking legacy refresh or graph button during initialization gives a friendly info toast
        ref_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_init_card",
                chat_id="oc_swarm_1",
                action_value=legacy_ref_val,
            ),
        )
        assert ref_resp["toast"]["type"] == "info"
        assert "初始化" in ref_resp["toast"]["content"]

        graph_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_init_card",
                chat_id="oc_swarm_1",
                action_value=graph_val,
            ),
        )
        assert graph_resp["toast"]["type"] == "info"
        assert "初始化" in graph_resp["toast"]["content"]

        release_turn.set()
        await asyncio.wait_for(task, timeout=5.0)
    finally:
        await orch.stop()


async def test_swarm_oob_graph_and_card_button_callbacks(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    sid = "8888bbbb-1111-2222-3333-444455556666"
    _seed_swarm(app_dir, sid, title="Callback Swarm")

    settings = _with_app_data(test_settings, app_dir)
    runner = _ScriptedRunner(
        lambda **kwargs: AgyTurnResult(conversation_id=sid, status="SUCCESS", response="ok")
    )
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        # 1. `/swarm graph <prefix>` renders and sends PNG
        await orch.handle_message(
            _make_msg("/swarm graph 8888bbbb", event_id="ev_g1", message_id="om_g1")
        )
        img_msgs = [m for m in fake_feishu_client.sent_messages if m.get("kind") == "image"]
        assert len(img_msgs) == 1

        # 2. `/swarm board 8888bbbb` sends board card with single `📊 显示协作图` button + auto-refresh footer
        await orch.handle_message(
            _make_msg("/swarm board 8888bbbb", event_id="ev_b1", message_id="om_b1")
        )
        board_card = fake_feishu_client.sent_messages[-1]["card"]
        btns = _card_buttons(board_card)
        assert [b["behaviors"][0]["value"]["action"] for b in btns] == ["swarm_graph"]
        assert btns[0]["text"]["content"] == "📊 显示协作图"
        graph_val = btns[0]["behaviors"][0]["value"]
        refresh_val = {**graph_val, "action": "swarm_refresh"}

        # 3. Legacy `🔄 刷新看板` callback still returns refreshed card immediately (backward compatibility)
        ref_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_card_1",
                chat_id="oc_swarm_1",
                action_value=refresh_val,
            ),
        )
        assert ref_resp["toast"]["type"] == "success"
        assert "Callback Swarm" in ref_resp["card"]["data"]["header"]["title"]["content"]

        # 4. Click `📊 显示协作图` -> schedules async graph upload & send
        graph_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_card_1",
                chat_id="oc_swarm_1",
                action_value=graph_val,
            ),
        )
        assert graph_resp["toast"]["type"] == "info"
        await asyncio.sleep(0.25)
        img_msgs_after = [m for m in fake_feishu_client.sent_messages if m.get("kind") == "image"]
        assert len(img_msgs_after) == 2

        # 5. Click `📋 查看 Swarm 看板` (`swarm_open_board`)
        open_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_card_2",
                chat_id="oc_swarm_1",
                action_value={**refresh_val, "action": "swarm_open_board"},
            ),
        )
        assert open_resp["toast"]["type"] == "success"
        await asyncio.sleep(0.1)
        assert any(
            m.get("card", {}).get("header", {}).get("title", {}).get("content") == "🐝 Callback Swarm"
            for m in fake_feishu_client.sent_messages
        )

        # 6. `/` menu `swarm` button works cleanly
        menu_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_menu_1",
                chat_id="oc_swarm_1",
                action_value={
                    "action": "menu_exec",
                    "menu_cmd": "swarm",
                    "session_key": "oc_swarm_1::thread::om_swarm_root",
                    "feishu_chat_id": "oc_swarm_1",
                    "reply_to_message_id": "om_swarm_root",
                    "reply_in_thread": True,
                    "requester_open_id": "ou_owner_1",
                    "from_menu": True,
                },
            ),
        )
        assert menu_resp["toast"]["type"] == "info"
        assert "Swarm" in menu_resp["card"]["data"]["header"]["title"]["content"]
    finally:
        await orch.stop()


# ======================================================================
# 5. Standalone Swarm Board Auto-Refresh Watchers (Fingerprint, Terminal, TTL, Cap, Menu Guard)
# ======================================================================
async def test_standalone_swarm_board_auto_refresh_lifecycle_and_fingerprint(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    sid = "dddd1111-1111-1111-1111-111111111111"
    sdir = _seed_swarm(app_dir, sid, title="Auto-Refresh Swarm")

    settings = _with_app_data(test_settings, app_dir)
    insp = SwarmInspectorService(settings)
    fp1 = insp.get_swarm_fingerprint(sid)
    assert fp1 is not None
    assert insp.get_swarm_fingerprint(sid) == fp1
    assert insp.get_swarm_fingerprint("00000000-0000-0000-0000-000000000000") is None

    runner = _ScriptedRunner(
        lambda **kwargs: AgyTurnResult(conversation_id=sid, status="SUCCESS", response="ok")
    )
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    orch._swarm_board_poll_interval_seconds = 0.03
    orch._swarm_board_watch_ttl_seconds = 5.0
    await orch.start()
    try:
        # 1. `/swarm board` starts watcher and renders `🔄 自动刷新中`
        await orch.handle_message(
            _make_msg(f"/swarm board {sid[:8]}", event_id="ev_ar1", message_id="om_ar1")
        )
        board_msg = fake_feishu_client.sent_messages[-1]
        board_msg_id = board_msg["message_id"]
        assert "🔄 自动刷新中" in _card_md(board_msg["card"])
        assert board_msg_id in orch._swarm_board_watchers

        # 2. When files are unchanged across several poll ticks -> ZERO Feishu PATCH calls!
        await asyncio.sleep(0.12)
        assert [u for u in fake_feishu_client.updated_cards if u["message_id"] == board_msg_id] == []

        # 3. Append a new board post -> watcher detects fingerprint change and patches card!
        with (sdir / "board.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "seq": 5,
                        "agent": "backend",
                        "text": "@coordinator New live progress update!",
                        "time": "2026-12-19 10:05:00",
                    }
                )
                + "\n"
            )
        await asyncio.sleep(0.12)
        updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == board_msg_id]
        assert len(updates) == 1
        assert "New live progress update!" in _card_md(updates[-1]["card"])
        assert "🔄 自动刷新中" in _card_md(updates[-1]["card"])

        # 4. Transition swarm to completed -> final patch clears `🔄 自动刷新中` and watcher exits!
        members_doc = json.loads((sdir / "members.json").read_text(encoding="utf-8"))
        members_doc["members"]["backend"]["wake_mode"] = "mentions"
        members_doc["members"]["backend"]["killed"] = True
        members_doc["members"]["verifier"]["killed"] = True
        (sdir / "members.json").write_text(json.dumps(members_doc), encoding="utf-8")
        await asyncio.sleep(0.12)
        updates_done = [u for u in fake_feishu_client.updated_cards if u["message_id"] == board_msg_id]
        assert len(updates_done) == 2
        assert "协作已完成" in _card_md(updates_done[-1]["card"])
        assert "🔄 自动刷新中" not in _card_md(updates_done[-1]["card"])
        assert board_msg_id not in orch._swarm_board_watchers
    finally:
        await orch.stop()


async def test_completed_swarm_does_not_hijack_subsequent_normal_turns_and_board_shows_reply_and_heartbeat(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    import os

    app_dir = tmp_path / "antigravity-cli"
    sid = "ffff1111-1111-1111-1111-111111111111"
    sdir = _seed_swarm(
        app_dir,
        sid,
        title="Old Finished Swarm",
        members={
            "coordinator": {"role": "coordinator", "phase": "RUNNING", "wake_mode": "mentions", "killed": False},
            "worker-a": {"role": "worker", "phase": "KILLED", "wake_mode": "mentions", "killed": True},
        },
        posts=[
            {"seq": 1, "agent": "coordinator", "text": "@worker-a do work", "kind": "brief"},
            {"seq": 2, "agent": "coordinator", "text": "[done] Finished an hour ago."},
        ],
    )
    # Seed coordinator's latest visible reply in transcript.jsonl
    logs_dir = sdir.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T05:16:18Z",
                "content": "这是主对话刚才返回的总结内容。",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # Seed worker sub-agent transcript to verify collapsible sub-agent panel reads live transcript activity
    worker_cid = "11111111-1111-1111-1111-111111111111"
    worker_logs = app_dir / "brain" / worker_cid / ".system_generated" / "logs"
    worker_logs.mkdir(parents=True, exist_ok=True)
    (worker_logs / "transcript.jsonl").write_text(
        json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-19T05:17:00Z",
                "content": "子智能体 backend 已完成 API 联调并跑通全部用例。",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    members_doc_w = json.loads((sdir / "members.json").read_text(encoding="utf-8"))
    members_doc_w["members"]["worker-a"]["conversation_id"] = worker_cid
    # Simulate agy flipping coordinator to wake_mode="working" and bumping members.json mtime on a normal follow-up turn
    members_doc_w["members"]["coordinator"]["wake_mode"] = "working"
    (sdir / "members.json").write_text(json.dumps(members_doc_w), encoding="utf-8")
    # Backdate board.jsonl / swarm.json by 10 minutes (leave members.json fresh!)
    old_ts = (sdir / "board.jsonl").stat().st_mtime - 600
    for fname in ("board.jsonl", "swarm.json"):
        p = sdir / fname
        if p.is_file():
            os.utime(p, (old_ts, old_ts))

    settings = _with_app_data(test_settings, app_dir, swarm_auto_graph=False)
    insp = SwarmInspectorService(settings)
    snap = insp.inspect_swarm(sid)
    assert snap is not None
    assert snap.status == "completed"
    assert "这是主对话刚才返回的总结内容" in snap.coordinator_latest_reply
    worker_m = next(m for m in snap.members if m.name == "worker-a")
    assert "子智能体 backend 已完成 API 联调" in worker_m.latest_activity
    board_card = build_swarm_board_card(snap, auto_refreshing=True, refreshed_clock="13:50:00")
    assert "💬 主对话最新回复" in _card_md(board_card)
    assert "这是主对话刚才返回的总结内容" in _card_md(board_card)
    assert "🔄 更新于 13:50:00" in board_card["header"]["subtitle"]["content"]
    board_panels = [el for el in board_card["body"]["elements"] if el.get("tag") == "collapsible_panel"]
    assert len(board_panels) == 1
    assert board_panels[0]["expanded"] is False
    assert "子智能体 backend 已完成 API 联调" in board_panels[0]["elements"][0]["content"]

    # Subsequent normal turn on this conversation must NOT be hijacked by the stale completed Swarm
    async def _normal_handler(**kwargs: Any) -> AgyTurnResult:
        await kwargs["on_event"](AgyStreamEvent(event_type="init", conversation_id=sid))
        await kwargs["on_event"](
            AgyStreamEvent(
                event_type="tool_call",
                conversation_id=sid,
                text="read_file: config.yaml",
                step_type="tool",
                state="ACTIVE",
                raw={"step_update": {"step_index": 1, "tool_name": "read_file"}},
            )
        )
        return AgyTurnResult(conversation_id=sid, status="SUCCESS", response="普通问答正常回复")

    session_key = "oc_swarm_1::thread::om_swarm_root"
    orch = BridgeOrchestrator(
        settings, fake_feishu_client, _DummyDocsService(), _ScriptedRunner(_normal_handler), state_store
    )
    sess = orch._ensure_session(session_key)
    state_store.upsert_session(sess.model_copy(update={"agy_conversation_id": sid}))
    await orch.start()
    try:
        await orch.handle_message(
            _make_msg("顺便帮我查个配置", event_id="ev_norm1", message_id="om_norm1")
        )
        assert fake_feishu_client.updated_cards
        stream_cards = [
            u["card"]
            for u in fake_feishu_client.updated_cards
            if not u["card"]["header"]["title"]["content"].startswith("✅")
        ]
        assert stream_cards
        assert all("Swarm" not in c["header"]["title"]["content"] for c in stream_cards)
        assert all("Old Finished Swarm" not in _card_md(c) for c in stream_cards)

        final_card = fake_feishu_client.updated_cards[-1]["card"]
        assert final_card["header"]["title"]["content"] == "✅ Antigravity 回复"
    finally:
        await orch.stop()

    # Heartbeat refreshes standalone board card clock even when swarm files haven't changed
    sid_hb = "ffff2222-1111-1111-1111-111111111111"
    _seed_swarm(app_dir, sid_hb, title="Heartbeat Swarm")
    fake_feishu_client.updated_cards.clear()
    orch2 = BridgeOrchestrator(
        settings, fake_feishu_client, _DummyDocsService(), _ScriptedRunner(_normal_handler), state_store
    )
    orch2._swarm_board_poll_interval_seconds = 0.02
    orch2._swarm_board_heartbeat_seconds = 0.06
    await orch2.start()
    try:
        await orch2.handle_message(
            _make_msg(f"/swarm board {sid_hb[:8]}", event_id="ev_hb1", message_id="om_hb1")
        )
        b_msg_id = fake_feishu_client.sent_messages[-1]["message_id"]
        await asyncio.sleep(0.14)
        hb_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == b_msg_id]
        assert len(hb_updates) >= 1
        assert "🔄 更新于" in hb_updates[-1]["card"]["header"]["subtitle"]["content"]
    finally:
        await orch2.stop()


async def test_swarm_board_watcher_cap_ttl_menu_back_guard_and_stop(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "antigravity-cli"
    sid = "eeee1111-1111-1111-1111-111111111111"
    sdir = _seed_swarm(app_dir, sid, title="Menu & Cap Swarm")

    settings = _with_app_data(test_settings, app_dir)
    runner = _ScriptedRunner(
        lambda **kwargs: AgyTurnResult(conversation_id=sid, status="SUCCESS", response="ok")
    )
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    orch._swarm_board_poll_interval_seconds = 0.03
    orch._swarm_board_watch_ttl_seconds = 0.15
    orch._max_active_swarm_board_watchers = 2

    from feishu_agent.models import ChatSession
    from feishu_agent.storage.store import iso_utc

    session_key = "oc_swarm_1::thread::om_swarm_root"
    state_store.upsert_session(
        ChatSession(
            chat_id=session_key,
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=sid,
            updated_at=iso_utc(),
        )
    )
    await orch.start()
    try:
        # 1. Menu `swarm` opens board in-place on `om_menu_card` and starts watcher
        menu_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_menu_card",
                chat_id="oc_swarm_1",
                action_value={
                    "action": "menu_exec",
                    "menu_cmd": "swarm",
                    "session_key": session_key,
                    "feishu_chat_id": "oc_swarm_1",
                    "reply_to_message_id": "om_swarm_root",
                    "reply_in_thread": True,
                    "requester_open_id": "ou_owner_1",
                    "from_menu": True,
                },
            ),
        )
        assert "🔄 自动刷新中" in _card_md(menu_resp["card"]["data"])
        await asyncio.sleep(0.02)
        assert "om_menu_card" in orch._swarm_board_watchers

        # 2. Clicking `menu_back` cancels the watcher immediately -> mutating board NEVER overwrites menu!
        back_resp = await asyncio.to_thread(
            orch.handle_card_action_sync,
            CardActionEvent(
                operator_open_id="ou_owner_1",
                open_message_id="om_menu_card",
                chat_id="oc_swarm_1",
                action_value={
                    "action": "menu_back",
                    "session_key": session_key,
                    "feishu_chat_id": "oc_swarm_1",
                    "reply_to_message_id": "om_swarm_root",
                    "reply_in_thread": True,
                    "requester_open_id": "ou_owner_1",
                },
            ),
        )
        assert back_resp["toast"]["type"] == "info"
        assert "om_menu_card" not in orch._swarm_board_watchers

        with (sdir / "board.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seq": 9, "agent": "backend", "text": "must not overwrite menu"}) + "\n")
        await asyncio.sleep(0.08)
        assert [u for u in fake_feishu_client.updated_cards if u["message_id"] == "om_menu_card"] == []

        # 3. Watcher cap (=2) FIFO-evicts oldest watcher + TTL expiry clears `🔄 自动刷新中`
        snap = orch.swarm_inspector.inspect_swarm(sid)
        assert snap is not None
        orch._start_swarm_board_watcher("om_w1", sid, initial_snapshot=snap, chat_id="oc_swarm_1")
        orch._start_swarm_board_watcher("om_w2", sid, initial_snapshot=snap, chat_id="oc_swarm_1")
        orch._start_swarm_board_watcher("om_w3", sid, initial_snapshot=snap, chat_id="oc_swarm_1")
        assert list(orch._swarm_board_watchers.keys()) == ["om_w2", "om_w3"]

        # Wait past TTL (0.15s) -> both watchers send final patch without `🔄 自动刷新中` and exit
        await asyncio.sleep(0.25)
        assert not orch._swarm_board_watchers
        for mid in ("om_w2", "om_w3"):
            mid_updates = [u for u in fake_feishu_client.updated_cards if u["message_id"] == mid]
            assert mid_updates
            assert "🔄 自动刷新中" not in _card_md(mid_updates[-1]["card"])

        # 4. `orch.stop()` cleanly cancels any active watcher
        orch._swarm_board_watch_ttl_seconds = 60.0
        orch._start_swarm_board_watcher("om_w_stop", sid, initial_snapshot=snap, chat_id="oc_swarm_1")
        assert "om_w_stop" in orch._swarm_board_watchers
    finally:
        await orch.stop()
    assert not orch._swarm_board_watchers
