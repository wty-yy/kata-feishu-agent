"""Tests for `agy` runtime info inspection and `/model`, `/usage`, `/context`, `/status` commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from feishu_agent.agy.conversations import LocalConversationsService
from feishu_agent.agy.runtime_info import (
    AgyRuntimeInfoService,
    AvailableModel,
    UsageBucket,
    UsageGroup,
    UsageReport,
    group_and_sort_models,
    parse_agy_models_output,
    parse_agy_usage_json,
)
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.models import AgyTurnResult, ChatSession, IncomingMessage
from feishu_agent.storage.store import StateStore, iso_utc


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content") or "")
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _make_msg(text: str, *, event_id: str, message_id: str, chat_id: str = "oc_chat_1") -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="p2p",
        sender_open_id="ou_owner_1",
        msg_type="text",
        text=text,
    )


class _StubRuntimeInfo(AgyRuntimeInfoService):
    """Deterministic AgyRuntimeInfoService overriding subprocess calls with canned data."""

    def __init__(
        self,
        settings: Settings,
        *,
        models: list[AvailableModel] | None = None,
        usage: UsageReport | None = None,
    ) -> None:
        super().__init__(settings)
        self._fake_models = models if models is not None else [
            AvailableModel(id="gemini-4-neon-high", display_name="Gemini 4 Neon (High)"),
            AvailableModel(id="gemini-4-neon-xhigh", display_name="Gemini 4 Neon (XHigh)"),
            AvailableModel(id="claude-sonnet-5-5-high", display_name="Claude Sonnet 5.5 (High)"),
        ]
        self._fake_usage = usage if usage is not None else UsageReport(
            groups=[
                UsageGroup(
                    name="Gemini Models",
                    description="Gemini 4 Neon, Carbon, Hydrogen",
                    buckets=[
                        UsageBucket(
                            id="gemini-weekly",
                            name="Weekly Limit Remaining",
                            window="weekly",
                            remaining_fraction=0.58,
                            remaining_percent=58,
                            reset_time_iso="2026-12-20T13:59:11Z",
                            reset_time_local="2026-12-20 21:59 CST",
                        ),
                        UsageBucket(
                            id="gemini-5h",
                            name="Five Hour Limit Remaining",
                            window="5h",
                            remaining_fraction=0.83,
                            remaining_percent=83,
                            reset_time_iso="2026-12-17T18:04:24Z",
                            reset_time_local="2026-12-18 02:04 CST",
                        ),
                    ],
                ),
                UsageGroup(
                    name="Claude and GPT models",
                    buckets=[
                        UsageBucket(
                            id="3p-weekly",
                            name="Weekly Limit Remaining",
                            window="weekly",
                            remaining_fraction=1.0,
                            remaining_percent=100,
                        )
                    ],
                ),
            ],
            description="Quota refreshes automatically.",
            fetched_at="2026-12-18 00:05:00 CST",
        )
        self.list_models_calls = 0

    def list_models(self, *, force_refresh: bool = False) -> list[AvailableModel]:
        self.list_models_calls += 1
        self._models_cache = list(self._fake_models)
        return list(self._fake_models)

    def get_usage(self) -> UsageReport:
        return self._fake_usage


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def resolve_doc(self, target_or_alias: str) -> Any:  # pragma: no cover
        raise NotImplementedError

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> Any:  # pragma: no cover
        raise NotImplementedError

    def get_outline(self, target_or_alias: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def append_markdown(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def upload_image_to_doc(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def prepare_replace_block(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def prepare_delete_blocks(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def execute_approved_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError


class _BlockingRunner:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
        self.started.set()
        await self.release.wait()
        return AgyTurnResult(conversation_id="11111111-2222-3333-4444-555555555555", status="SUCCESS", response="done")


def _seed_cli_env(tmp_path: Path, conv_id: str) -> Path:
    app_dir = tmp_path / "antigravity-cli"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (XHigh)", "toolPermission": "always-proceed"}),
        encoding="utf-8",
    )
    t_path = app_dir / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    t_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-17T15:00:00Z",
            "content": "<USER_REQUEST><<<BEGIN_USER_REQUEST>>>帮我查训练进度<<<END_USER_REQUEST>>></USER_REQUEST>",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-17T15:00:05Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 12000,
            "cache_read_tokens": 0,
            "output_tokens": 350,
            "tool_calls": [{"name": "run_command", "args": {}}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "created_at": "2026-12-17T15:00:07Z",
            "content": "ok",
        },
        {
            "step_index": 3,
            "type": "CHECKPOINT",
            "created_at": "2026-12-17T15:20:00Z",
            "input_tokens": 2500,
            "cache_read_tokens": 497500,
            "output_tokens": 3000,
            "content": "# Resuming from a compaction",
        },
        {
            "step_index": 4,
            "type": "USER_INPUT",
            "created_at": "2026-12-17T15:25:00Z",
            "content": "<USER_REQUEST>继续检查</USER_REQUEST>",
        },
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-17T15:25:10Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 3500,
            "cache_read_tokens": 246500,
            "output_tokens": 600,
            "tool_calls": [{"name": "read_file", "args": {}}, {"name": "call_mcp_tool", "args": {}}],
        },
    ]
    t_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")

    meta_dir = app_dir / "cache"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "conversation_metadata.json").write_text(
        json.dumps(
            {
                "conversations": {
                    conv_id: {
                        "summary": {
                            "ID": conv_id,
                            "Title": "训练进度巡检",
                            "WorkspaceURIs": ["file:///home/tester/workspace/notes"],
                        }
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return app_dir


def test_parse_agy_models_output_handles_spinners_and_ansi() -> None:
    raw = (
        "\r⠋ Fetching available models...\r⠙ Fetching available models...\r"
        "\x1b[0mgemini-4-neon-high             Gemini 4 Neon (High)\n"
        "gemini-4-neon-xhigh            Gemini 4 Neon (XHigh)\n"
        "claude-sonnet-5-5-high         Claude Sonnet 5.5 (High)\n"
    )
    models = parse_agy_models_output(raw)
    assert [(m.id, m.display_name) for m in models] == [
        ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
        ("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
        ("claude-sonnet-5-5-high", "Claude Sonnet 5.5 (High)"),
    ]


def test_group_and_sort_models_two_level_high_to_low() -> None:
    raw_models = [
        AvailableModel(id="gemini-4-neon-high", display_name="Gemini 4 Neon (High)"),
        AvailableModel(id="gemini-4-neon-low", display_name="Gemini 4 Neon (Low)"),
        AvailableModel(id="gemini-4-neon-xhigh", display_name="Gemini 4 Neon (XHigh)"),
        AvailableModel(id="gemini-4-neon-medium", display_name="Gemini 4 Neon (Medium)"),
        AvailableModel(id="claude-opus-5-5-low", display_name="Claude Opus 5.5 (Low)"),
        AvailableModel(id="claude-opus-5-5-high", display_name="Claude Opus 5.5 (High)"),
        AvailableModel(id="claude-opus-5-5-medium", display_name="Claude Opus 5.5 (Medium)"),
    ]
    grouped = group_and_sort_models(raw_models)
    assert [fam for fam, _ in grouped] == ["Gemini 4 Neon", "Claude Opus 5.5"]
    assert [tier for tier, _ in grouped[0][1]] == ["XHigh", "High", "Medium", "Low"]
    assert [tier for tier, _ in grouped[1][1]] == ["High", "Medium", "Low"]


def test_parse_agy_usage_json_parses_groups_and_buckets() -> None:
    raw_json = json.dumps(
        {
            "status": "SUCCESS",
            "response": "Gemini Models\tWeekly Limit Remaining\t58%\t2026-12-20T13:59:11Z\n",
            "command": {
                "name": "usage",
                "data": {
                    "description": "Shared weekly and 5h buckets.",
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "description": "Neon, Carbon, Hydrogen",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0.5752,
                                    "reset_time": "2026-12-20T13:59:11Z",
                                }
                            ],
                        }
                    ],
                },
            },
        }
    )
    report = parse_agy_usage_json("\r⠋ Fetching usage...\n" + raw_json)
    assert len(report.groups) == 1
    assert report.groups[0].name == "Gemini Models"
    assert report.groups[0].buckets[0].remaining_percent == 58
    assert report.groups[0].buckets[0].reset_time_local != ""


async def test_model_list_switch_usage_context_and_enhanced_status(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    conv_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    app_dir = _seed_cli_env(tmp_path, conv_id)
    settings = test_settings.model_copy(
        update={
            "conversations": test_settings.conversations.model_copy(
                update={"app_data_dirs": [str(app_dir)]}
            )
        }
    )
    runtime_info = _StubRuntimeInfo(settings)
    convs = LocalConversationsService(settings)
    runner = _BlockingRunner()
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        conversations_service=convs,
        runtime_info=runtime_info,
    )
    await orch.start()
    try:
        # Bind session to seeded conversation with NO model_override (tests real CLI default detection!)
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_chat_1",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_id,
                model_override=None,
                updated_at=iso_utc(),
            )
        )

        # 1. /status must show REAL active model (not "CLI 默认") + full context telemetry
        await orch.handle_message(_make_msg("/status", event_id="e1", message_id="m1"))
        status_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
        assert "Gemini 4 Neon (XHigh)" in status_md
        assert "gemini-4-neon-xhigh" in status_md
        assert "(CLI 默认)" not in status_md
        assert "250.0K" in status_md  # 3500 + 246500
        assert "25.0%" in status_md   # 250K / 1M
        assert "98.6%" in status_md   # 246500 / 250000 cache hit
        assert "用户 `2` 轮" in status_md
        assert "工具调用 `3` 次" in status_md
        assert "上下文压缩" in status_md and "`1` 次" in status_md
        assert "训练进度巡检" in status_md

        # 2. /model (no args) renders 2-level grouped High->Low list and marks current one
        await orch.handle_message(_make_msg("/model", event_id="e2", message_id="m2"))
        model_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
        assert "**Gemini 4 Neon**" in model_md
        assert "**Claude Sonnet 5.5**" in model_md
        assert model_md.index("gemini-4-neon-xhigh") < model_md.index("gemini-4-neon-high")
        assert "`[1]` **XHigh**" in model_md
        assert "`[2]` **High**" in model_md
        assert "`[3]` **High**" in model_md
        assert "✅" in model_md

        # 3. /model <1-based index> matches sorted display order ([1]=XHigh, [2]=High, [3]=Claude Sonnet High)
        await orch.handle_message(_make_msg("/model 2", event_id="e3a", message_id="m3a"))
        sess = state_store.get_session("oc_chat_1")
        assert sess is not None and sess.model_override == "gemini-4-neon-high"

        await orch.handle_message(_make_msg("/model 3", event_id="e3", message_id="m3"))
        sess = state_store.get_session("oc_chat_1")
        assert sess is not None and sess.model_override == "claude-sonnet-5-5-high"
        assert "Claude Sonnet 5.5 (High)" in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        # 4. /model <display name with spaces> also resolves cleanly
        await orch.handle_message(_make_msg("/model Gemini 4 Neon (High)", event_id="e4", message_id="m4"))
        sess = state_store.get_session("oc_chat_1")
        assert sess is not None and sess.model_override == "gemini-4-neon-high"

        # 5. /model default restores CLI default and displays real default model
        await orch.handle_message(_make_msg("/model default", event_id="e5", message_id="m5"))
        sess = state_store.get_session("oc_chat_1")
        assert sess is not None and sess.model_override is None
        assert "Gemini 4 Neon (XHigh)" in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        # 6. /usage renders quota groups & progress bars
        await orch.handle_message(_make_msg("/usage", event_id="e6", message_id="m6"))
        usage_card = fake_feishu_client.sent_messages[-1]["card"]
        usage_md = _card_md(usage_card)
        assert "配额用量" in usage_card["header"]["title"]["content"]
        assert "Gemini Models" in usage_md
        assert "58%" in usage_md
        assert "83%" in usage_md
        assert "Claude and GPT models" in usage_md
        assert "100%" in usage_md

        # 7. /context renders dedicated complete context card (and works with external ID prefix too)
        await orch.handle_message(_make_msg("/context", event_id="e7", message_id="m7"))
        ctx_card = fake_feishu_client.sent_messages[-1]["card"]
        ctx_md = _card_md(ctx_card)
        assert "Context" in ctx_card["header"]["title"]["content"]
        assert "250.0K" in ctx_md
        assert "500.0K" in ctx_md  # compaction tokens

        await orch.handle_message(_make_msg("/context aaaaaaaa", event_id="e8", message_id="m8"))
        ext_ctx_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "aaaaaaaa" in ext_ctx_card["header"]["subtitle"]["content"]
        assert "250.0K" in _card_md(ext_ctx_card)

        # 8. Out-of-band check: /usage, /context, /model respond immediately while an AI turn is blocked
        turn_task = asyncio.create_task(
            orch.handle_message(_make_msg("Long running prompt", event_id="e9", message_id="m9"))
        )
        await asyncio.wait_for(runner.started.wait(), timeout=3.0)

        await asyncio.wait_for(
            orch.handle_message(_make_msg("/usage", event_id="e10", message_id="m10")),
            timeout=2.0,
        )
        assert "Gemini Models" in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        await asyncio.wait_for(
            orch.handle_message(_make_msg("/context", event_id="e11", message_id="m11")),
            timeout=2.0,
        )
        assert "🟢 执行中" in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        await asyncio.wait_for(
            orch.handle_message(_make_msg("/model", event_id="e12", message_id="m12")),
            timeout=2.0,
        )
        assert "可用模型列表" in _card_md(fake_feishu_client.sent_messages[-1]["card"])

        runner.release.set()
        await asyncio.wait_for(turn_task, timeout=3.0)
    finally:
        await orch.stop()


async def test_compact_command_flow_and_runner_flag(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    from feishu_agent.agy.runner import AgyRunner

    # 1. Verify AgyRunner omits --disable-slash-commands ONLY when allow_slash_commands=True
    real_runner = AgyRunner(test_settings)
    normal_cmd = real_runner.build_command(prompt="/compact", conversation_id="conv_x")
    assert "--disable-slash-commands" in normal_cmd
    compact_cmd = real_runner.build_command(
        prompt="/compact",
        conversation_id="conv_x",
        allow_slash_commands=True,
    )
    assert "--disable-slash-commands" not in compact_cmd
    assert compact_cmd[-2:] == ["-p", "/compact"]

    # 2. Seed conversation transcript and simulate real CHECKPOINT append during /compact
    conv_id = "cccccccc-dddd-eeee-ffff-000000000001"
    app_dir = _seed_cli_env(tmp_path, conv_id)
    t_path = app_dir / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    settings = test_settings.model_copy(
        update={
            "conversations": test_settings.conversations.model_copy(
                update={"app_data_dirs": [str(app_dir)]}
            )
        }
    )

    class _CompactStubRunner:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
            self.calls.append(kwargs)
            # Simulate native agy writing a CHECKPOINT summary step
            with t_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 6,
                            "type": "CHECKPOINT",
                            "status": "DONE",
                            "created_at": "2026-12-17T16:15:00Z",
                            "input_tokens": 3500,
                            "cache_read_tokens": 246500,
                            "output_tokens": 4000,
                            "content": "# Resuming from a compaction",
                        }
                    )
                    + "\n"
                )
            return AgyTurnResult(
                conversation_id=conv_id,
                status="SUCCESS",
                response="",
                duration_seconds=6.4,
            )

    runner = _CompactStubRunner()
    runtime_info = _StubRuntimeInfo(settings)
    orch = BridgeOrchestrator(
        settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        runner,  # type: ignore[arg-type]
        state_store,
        runtime_info=runtime_info,
    )
    await orch.start()
    try:
        # Fresh chat without conversation_id -> polite info card, runner not called
        await orch.handle_message(_make_msg("/compact", event_id="c1", message_id="cm1"))
        assert "暂无可压缩" in fake_feishu_client.sent_messages[-1]["card"]["header"]["title"]["content"]
        assert len(runner.calls) == 0

        # Bind conversation and run `/compact 保留训练参数`
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_chat_1",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_id,
                updated_at=iso_utc(),
            )
        )
        await orch.handle_message(
            _make_msg("/compact 保留训练参数", event_id="c2", message_id="cm2")
        )
        assert len(runner.calls) == 1
        assert runner.calls[0]["prompt"] == "/compact 保留训练参数"
        assert runner.calls[0]["allow_slash_commands"] is True
        assert runner.calls[0]["conversation_id"] == conv_id

        # Final card (>6s) delivered as a NEW notification card (progress card recalled) with token reduction & summary
        done_card = fake_feishu_client.sent_messages[-1]["card"]
        assert "压缩完成" in done_card["header"]["title"]["content"]
        assert "压缩完成" in done_card["config"]["summary"]["content"]
        assert len(fake_feishu_client.deleted_messages) == 1
        done_md = _card_md(done_card)
        assert "保留训练参数" in done_md
        assert "250.0K" in done_md
        assert "4.0K" in done_md
        assert "98.4%" in done_md
        assert "`2` 次" in done_md

        # Subsequent `/context` reflects newly compacted summary size (~4.0K, not stale 250.0K!)
        await orch.handle_message(_make_msg("/context", event_id="c3", message_id="cm3"))
        ctx_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
        assert "4.0K" in ctx_md
        assert "已压缩摘要" in ctx_md
    finally:
        await orch.stop()


async def test_live_streaming_progress_trailing_flush_and_timeline(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """Verify rapid agent_response(DONE) -> tool(ACTIVE) does not drop tool progress and renders CLI-style timeline."""
    from feishu_agent.agy.runner import parse_stream_json_line
    from feishu_agent.bridge.orchestrator import TurnProgressTracker

    # 1. Unit-test TurnProgressTracker directly
    tracker = TurnProgressTracker(started_at=100.0)
    ev1 = parse_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_index": 1, "state": "DONE", "step_type": "agent_response"},
            }
        )
    )
    ev2 = parse_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 2,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "run_command",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "ssh gpu-node-a nvidia-smi"},
                    },
                },
            }
        )
    )
    ev3 = parse_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 2,
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "run_command",
                    "duration_seconds": 1.4,
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "ssh gpu-node-a nvidia-smi"},
                    },
                },
            }
        )
    )
    assert ev1 and ev2 and ev3
    tracker.on_event(ev1, now=101.0)
    assert "agent_response" not in tracker.status_line
    tracker.on_event(ev2, now=101.01)
    active_lines = tracker.render_progress_lines(now=105.01)
    assert len(active_lines) == 1
    assert "🔄" in active_lines[0] and "执行命令" in active_lines[0] and "ssh gpu-node-a nvidia-smi" in active_lines[0]
    assert "执行中 4s" in active_lines[0]

    tracker.on_event(ev3, now=102.41)
    done_lines = tracker.render_progress_lines(now=103.0)
    assert "✅" in done_lines[0] and "1.4s" in done_lines[0]

    # 2. End-to-end orchestrator trailing-edge flush test: tool(ACTIVE) fires 10ms after status, runs 0.6s
    fast_settings = test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(
                update={"card_update_interval_seconds": 0.25}
            )
        }
    )

    class _StreamingToolRunner:
        async def run_turn(self, **kwargs: Any) -> AgyTurnResult:
            on_event = kwargs.get("on_event")
            if on_event is not None:
                await on_event(ev1)
                await asyncio.sleep(0.01)
                await on_event(ev2)
                await asyncio.sleep(0.45)  # long enough for trailing-edge ticker to flush!
                await on_event(ev3)
            return AgyTurnResult(
                conversation_id="conv_stream_1",
                status="SUCCESS",
                response="检查完成。",
                duration_seconds=0.5,
            )

    orch = BridgeOrchestrator(
        fast_settings,
        fake_feishu_client,
        _DummyDocsService(),  # type: ignore[arg-type]
        _StreamingToolRunner(),  # type: ignore[arg-type]
        state_store,
        runtime_info=_StubRuntimeInfo(fast_settings),
    )
    await orch.start()
    try:
        await orch.handle_message(_make_msg("查 GPU", event_id="st1", message_id="stm1"))
        all_updates = [_card_md(u["card"]) for u in fake_feishu_client.updated_cards]
        # Intermediate streaming update MUST contain the active tool (not frozen on agent_response!)
        assert any("ssh gpu-node-a nvidia-smi" in md and "执行进度" in md for md in all_updates)
        assert not any("agent_response (DONE)" in md for md in all_updates)
        # Final card MUST be the green reply card with tool call count
        final_card = fake_feishu_client.updated_cards[-1]["card"]
        assert final_card["header"]["template"] == "green"
        assert "检查完成。" in _card_md(final_card)
        assert "工具：`1` 次" in _card_md(final_card)
    finally:
        await orch.stop()
