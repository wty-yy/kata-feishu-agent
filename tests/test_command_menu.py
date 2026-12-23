"""Tests for `/` interactive command palette, short aliases, topic isolation, model dropdown, and global account buttons."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from feishu_agent.agy.runtime_info import (
    DEFAULT_ACCOUNT_SETTING_KEY,
    AgyRuntimeInfoService,
    AvailableModel,
    UsageBucket,
    UsageGroup,
    UsageReport,
)
from feishu_agent.bridge.commands import SlashCommandHandler
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.feishu.ws_bridge import parse_card_action_event
from feishu_agent.models import AgyTurnResult, CardActionEvent, IncomingMessage
from feishu_agent.storage.store import StateStore


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content") or "")
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _card_title(card: dict[str, Any]) -> str:
    return str(card.get("header", {}).get("title", {}).get("content") or "")


def _collect_button_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for el in card.get("body", {}).get("elements", []):
        if el.get("tag") == "column_set":
            for col in el.get("columns", []):
                for item in col.get("elements", []):
                    for beh in item.get("behaviors", []):
                        if isinstance(beh.get("value"), dict):
                            values.append(beh["value"])
    return values


def _collect_selects(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        el
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "select_static"
    ]


def _make_executable(path: Path) -> Path:
    path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_group_thread_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    root_id: str,
    chat_id: str = "oc_grp_topic",
    sender_open_id: str = "ou_owner_1",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type="group",
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
        root_id=root_id,
    )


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


class _StubRunner:
    def __init__(self, *, block_turn: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.block_turn = block_turn
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: Any = None,
        cancel_event: Any = None,
        allow_slash_commands: bool = False,
        **extra: Any,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "conversation_id": conversation_id,
                "model": model,
                "binary": binary,
                "allow_slash_commands": allow_slash_commands,
            }
        )
        self.started.set()
        if self.block_turn and not allow_slash_commands:
            if cancel_event is not None:
                done, _ = await asyncio.wait(
                    [
                        asyncio.create_task(self.release.wait()),
                        asyncio.create_task(cancel_event.wait()),
                    ],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in done:
                    t.result()
                if cancel_event.is_set():
                    from feishu_agent.exceptions import AgyCancelledError

                    raise AgyCancelledError("cancelled by menu")
            else:
                await self.release.wait()
        return AgyTurnResult(
            conversation_id=conversation_id or "11111111-2222-3333-4444-555555555555",
            status="SUCCESS",
            response="ok",
            duration_seconds=0.5,
        )


class _MenuRuntimeInfo(AgyRuntimeInfoService):
    def __init__(
        self,
        settings: Settings,
        *,
        account_labels_path: Path,
        profile_bin_dirs: list[Path],
    ) -> None:
        super().__init__(
            settings,
            account_labels_path=account_labels_path,
            profile_bin_dirs=profile_bin_dirs,
        )
        self._canned_models = [
            AvailableModel(id="gemini-4-neon-xhigh", display_name="Gemini Neon (XHigh)"),
            AvailableModel(id="gemini-4-neon-high", display_name="Gemini Neon (High)"),
            AvailableModel(id="claude-sonnet-5-5-high", display_name="Claude Sonnet 5.5 (High)"),
        ]

    def list_models(self, *, force_refresh: bool = False) -> list[AvailableModel]:
        self._models_cache = list(self._canned_models)
        self._models_cache_by_binary[self.settings.agy.binary] = (1e12, list(self._canned_models))
        return list(self._canned_models)

    def list_models_for_account(
        self,
        *,
        force_refresh: bool = False,
        binary: str | None = None,
    ) -> list[AvailableModel]:
        eff = (binary or self.settings.agy.binary).strip() or self.settings.agy.binary
        self._models_cache = list(self._canned_models)
        self._models_cache_by_binary[eff] = (1e12, list(self._canned_models))
        return list(self._canned_models)

    def get_usage_for_account(self, account: Any) -> UsageReport:
        pct = {"agy": 28, "agy2": 65, "agy3": 100}.get(account.name, 50)
        return UsageReport(
            groups=[
                UsageGroup(
                    name="Gemini Models",
                    buckets=[
                        UsageBucket(
                            name="Weekly",
                            remaining_fraction=pct / 100.0,
                            remaining_percent=pct,
                        )
                    ],
                )
            ],
            fetched_at="2026-12-19 10:35:00 CST",
            account_name=account.name,
            account_label=account.label,
        )


def _setup_env(tmp_path: Path, test_settings: Settings) -> tuple[Settings, Path, Path]:
    bin_dir = tmp_path / "bins"
    bin_dir.mkdir()
    agy_bin = _make_executable(bin_dir / "agy")
    _make_executable(bin_dir / "agy2")
    _make_executable(bin_dir / "agy3")
    labels = tmp_path / "account-labels.env"
    labels.write_text("agy1=acct_one\nagy2=acct_two\n", encoding="utf-8")
    updated = test_settings.model_copy(
        update={
            "feishu": test_settings.feishu.model_copy(
                update={"require_group_mention": False, "group_session_scope": "thread"}
            ),
            "agy": test_settings.agy.model_copy(update={"binary": str(agy_bin)}),
        }
    )
    return updated, bin_dir, labels


def test_parse_command_menu_and_short_aliases() -> None:
    assert SlashCommandHandler.parse_command("/") == ("/", [])
    assert SlashCommandHandler.parse_command("  /  ") == ("/", [])
    # Bare `/` with trailing words must NOT be hijacked as a command
    assert SlashCommandHandler.parse_command("/ some ordinary text") is None
    assert SlashCommandHandler.parse_command("/home/tester/file.py") is None

    assert SlashCommandHandler.canonical_command("/") == "/menu"
    assert SlashCommandHandler.canonical_command("/?") == "/menu"
    assert SlashCommandHandler.canonical_command("/m") == "/menu"
    assert SlashCommandHandler.canonical_command("/menu") == "/menu"
    assert SlashCommandHandler.canonical_command("/s") == "/status"
    assert SlashCommandHandler.canonical_command("/a") == "/account"
    assert SlashCommandHandler.canonical_command("/u") == "/usage"
    assert SlashCommandHandler.canonical_command("/c") == "/context"
    assert SlashCommandHandler.canonical_command("/h") == "/help"
    assert SlashCommandHandler.canonical_command("/mod") == "/model"


def test_parse_card_action_event_extracts_dropdown_option() -> None:
    fake_event = SimpleNamespace(
        header=SimpleNamespace(event_id="ev_opt_1"),
        event=SimpleNamespace(
            operator=SimpleNamespace(open_id="ou_owner_1"),
            context=SimpleNamespace(open_message_id="om_card_99", open_chat_id="oc_1"),
            action=SimpleNamespace(
                value={"action": "switch_model", "session_key": "oc_1"},
                option="claude-sonnet-5-5-high",
            ),
        ),
    )
    parsed = parse_card_action_event(fake_event)
    assert parsed.option == "claude-sonnet-5-5-high"
    assert parsed.action_value["action"] == "switch_model"


def test_slash_menu_topic_thread_isolation_buttons_and_model_dropdown(
    tmp_path: Path,
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: Any,
) -> None:
    settings, bin_dir, labels = _setup_env(tmp_path, test_settings)
    runtime_info = _MenuRuntimeInfo(
        settings,
        account_labels_path=labels,
        profile_bin_dirs=[bin_dir],
    )
    runner = _StubRunner()
    orch = BridgeOrchestrator(
        settings=settings,
        client=fake_feishu_client,
        docs_service=_DummyDocsService(),
        agy_runner=runner,
        store=state_store,
        runtime_info=runtime_info,
    )

    async def _scenario() -> None:
        await orch.start()
        try:
            # 1. Send bare `/` in Thread A -> opens command palette bound strictly to Thread A
            await orch.handle_message(
                _make_group_thread_msg("/", event_id="ev_1", message_id="m_1", root_id="om_thread_A")
            )
            sent_menu = fake_feishu_client.sent_messages[-1]
            assert sent_menu["reply_in_thread"] is True
            assert sent_menu["reply_to_message_id"] == "m_1"
            menu_card = sent_menu["card"]
            assert "快捷指令面板" in _card_title(menu_card)
            assert "当前话题" in _card_md(menu_card)

            btn_vals = _collect_button_values(menu_card)
            menu_cmds = {v["menu_cmd"] for v in btn_vals if v.get("action") == "menu_exec"}
            assert {"status", "context", "queue", "account", "model", "compact", "new", "cancel", "help", "usage_all", "goals", "convs"} <= menu_cmds
            thread_a_key = "oc_grp_topic::thread::om_thread_A"
            assert all(v["session_key"] == thread_a_key for v in btn_vals)
            # Mobile-safe <=2-column full-width layout (no 3-column ellipsis truncation) and uniform neutral button style
            menu_col_sets = [el for el in menu_card["body"]["elements"] if el.get("tag") == "column_set"]
            assert len(menu_col_sets) >= 6
            assert all(
                1 <= len(cs["columns"]) <= 2
                and (cs["flex_mode"] == "bisect" if len(cs["columns"]) == 2 else cs["flex_mode"] == "none")
                for cs in menu_col_sets
            )
            assert all(
                col["width"] == "weighted"
                and col["elements"][0]["width"] == "fill"
                and col["elements"][0]["type"] == "default"
                for cs in menu_col_sets
                for col in cs["columns"]
            )

            # 2. Click `account` in Thread A menu -> in-place account card with session + global buttons + back button
            acct_btn = next(v for v in btn_vals if v.get("menu_cmd") == "account")
            res_acct = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=acct_btn,
                )
            )
            acct_card = res_acct["card"]["data"]
            assert "账号管理" in _card_title(acct_card)
            acct_vals = _collect_button_values(acct_card)
            assert any(v.get("action") == "menu_back" for v in acct_vals)
            # Switch Thread A session account to agy2 (must NOT affect Thread B)
            sw_a_btn = next(
                v for v in acct_vals
                if v.get("action") == "switch_account" and v.get("scope") == "session" and v.get("account") == "agy2"
            )
            res_sw = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=sw_a_btn,
                )
            )
            assert res_sw["toast"]["type"] == "success"
            assert state_store.get_session(thread_a_key).account_override == "agy2"  # type: ignore[union-attr]
            # Still has back button after refreshing in-place!
            assert any(v.get("action") == "menu_back" for v in _collect_button_values(res_sw["card"]["data"]))

            # Click global default button (`scope="global"`, `agy3`) -> updates global default cleanly
            sw_global_btn = next(
                v for v in _collect_button_values(res_sw["card"]["data"])
                if v.get("action") == "switch_account" and v.get("scope") == "global" and v.get("account") == "agy3"
            )
            res_glob = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=sw_global_btn,
                )
            )
            assert res_glob["toast"]["type"] == "success"
            assert state_store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) == "agy3"

            # Verify Thread B inherits global default (`agy3`) while Thread A keeps its `agy2` override
            await orch.handle_message(
                _make_group_thread_msg("/s", event_id="ev_b1", message_id="m_b1", root_id="om_thread_B")
            )
            status_b_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
            assert "`agy3`" in status_b_md
            assert "运行时全局默认" in status_b_md

            # 3. Click `menu_back` -> returns to Thread A command palette showing `agy2`
            back_btn = next(v for v in _collect_button_values(res_glob["card"]["data"]) if v.get("action") == "menu_back")
            res_back = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=back_btn,
                )
            )
            assert "快捷指令面板" in _card_title(res_back["card"]["data"])
            assert "agy2" in _card_md(res_back["card"]["data"])

            # 4. Click `usage_all` -> returns loading card immediately, then patches card asynchronously
            usage_btn = next(v for v in btn_vals if v.get("menu_cmd") == "usage_all")
            res_u = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=usage_btn,
                )
            )
            assert "正在并发查询" in _card_title(res_u["card"]["data"])
            # Wait briefly for background async patch
            for _ in range(30):
                if any("全部 Antigravity 账号配额对比" in _card_title(u["card"]) for u in fake_feishu_client.updated_cards):
                    break
                await asyncio.sleep(0.05)
            patched_usage = fake_feishu_client.updated_cards[-1]["card"]
            assert "全部 Antigravity 账号配额对比" in _card_title(patched_usage)
            assert any(v.get("action") == "menu_back" for v in _collect_button_values(patched_usage))

            # 5. Click `model` (cold cache -> async fetch -> patches card with `select_static` dropdown)
            model_btn = next(v for v in btn_vals if v.get("menu_cmd") == "model")
            orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=model_btn,
                )
            )
            for _ in range(30):
                if any("可用模型" in _card_title(u["card"]) for u in fake_feishu_client.updated_cards):
                    break
                await asyncio.sleep(0.05)
            model_card = fake_feishu_client.updated_cards[-1]["card"]
            selects = _collect_selects(model_card)
            assert len(selects) == 1
            sel_cb = selects[0]["behaviors"][0]["value"]
            assert sel_cb["action"] == "switch_model"

            # Select `claude-sonnet-5-5-high` via dropdown -> updates Thread A model override in-place
            res_mod = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=sel_cb,
                    option="claude-sonnet-5-5-high",
                )
            )
            assert res_mod["toast"]["type"] == "success"
            assert state_store.get_session(thread_a_key).model_override == "claude-sonnet-5-5-high"  # type: ignore[union-attr]
            assert any(v.get("action") == "menu_back" for v in _collect_button_values(res_mod["card"]["data"]))

            # Select `__default__` via dropdown -> clears Thread A model override
            res_mod_def = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=sent_menu["message_id"],
                    action_value=sel_cb,
                    option="__default__",
                )
            )
            assert res_mod_def["toast"]["type"] == "success"
            assert state_store.get_session(thread_a_key).model_override is None  # type: ignore[union-attr]

            # 6. Short aliases `/a`, `/u all`, `/c`, `/h`, `/m` work directly in topic threads
            for alias_cmd, expected_title_sub in [
                ("/a", "账号管理"),
                ("/u all", "配额对比"),
                ("/c", "上下文详情"),
                ("/h", "使用指南"),
                ("/m", "快捷指令面板"),
            ]:
                await orch.handle_message(
                    _make_group_thread_msg(
                        alias_cmd,
                        event_id=f"ev_alias_{alias_cmd}",
                        message_id=f"m_alias_{alias_cmd}",
                        root_id="om_thread_A",
                    )
                )
                assert expected_title_sub in _card_title(fake_feishu_client.sent_messages[-1]["card"])
        finally:
            await orch.stop()

    asyncio.run(_scenario())


def test_slash_menu_oob_while_running_cancel_and_compact(
    tmp_path: Path,
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: Any,
) -> None:
    settings, bin_dir, labels = _setup_env(tmp_path, test_settings)
    runtime_info = _MenuRuntimeInfo(
        settings,
        account_labels_path=labels,
        profile_bin_dirs=[bin_dir],
    )
    runner = _StubRunner(block_turn=True)
    orch = BridgeOrchestrator(
        settings=settings,
        client=fake_feishu_client,
        docs_service=_DummyDocsService(),
        agy_runner=runner,
        store=state_store,
        runtime_info=runtime_info,
    )

    async def _scenario() -> None:
        await orch.start()
        try:
            # Start a running turn in Thread A
            turn_task = asyncio.create_task(
                orch.handle_message(
                    _make_group_thread_msg("run long job", event_id="ev_r1", message_id="m_r1", root_id="om_tA")
                )
            )
            await asyncio.wait_for(runner.started.wait(), timeout=3.0)

            # Sending `/` while running responds immediately out-of-band showing 🟢 运行中
            await asyncio.wait_for(
                orch.handle_message(
                    _make_group_thread_msg("/", event_id="ev_m1", message_id="m_m1", root_id="om_tA")
                ),
                timeout=3.0,
            )
            menu_card = fake_feishu_client.sent_messages[-1]["card"]
            assert "🟢 运行中" in _card_md(menu_card)
            btn_vals = _collect_button_values(menu_card)

            # Clicking `compact` while running is blocked gracefully
            compact_btn = next(v for v in btn_vals if v.get("menu_cmd") == "compact")
            # Seed a conversation_id so we specifically hit the running-guard branch
            t_key = "oc_grp_topic::thread::om_tA"
            sess = state_store.get_session(t_key)
            assert sess is not None
            state_store.upsert_session(sess.model_copy(update={"agy_conversation_id": "11111111-2222-3333-4444-555555555555"}))
            res_busy = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=compact_btn)
            )
            assert res_busy["toast"]["type"] == "warning"

            # Clicking `cancel` interrupts the running turn immediately
            cancel_btn = next(v for v in btn_vals if v.get("menu_cmd") == "cancel")
            res_cancel = orch.handle_card_action_sync(
                CardActionEvent(operator_open_id="ou_owner_1", action_value=cancel_btn)
            )
            assert res_cancel["toast"]["type"] == "warning"
            await asyncio.wait_for(turn_task, timeout=3.0)

            # Now idle -> clicking `compact` enqueues and runs `/compact` inside Thread A
            res_compact = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    open_message_id=fake_feishu_client.sent_messages[-1]["message_id"],
                    action_value=compact_btn,
                )
            )
            assert res_compact["toast"]["type"] == "success"
            for _ in range(40):
                if any(c["allow_slash_commands"] and c["prompt"] == "/compact" for c in runner.calls):
                    break
                await asyncio.sleep(0.05)
            assert any(c["allow_slash_commands"] and c["prompt"] == "/compact" for c in runner.calls)
        finally:
            await orch.stop()

    asyncio.run(_scenario())
