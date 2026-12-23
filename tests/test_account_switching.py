"""Tests for multi-account `agy` discovery, hot-switching (`/account`), `/usage all`, and account display."""

from __future__ import annotations

import asyncio
import sqlite3
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from feishu_agent.agy.prompt_builder import PromptBuilder
from feishu_agent.agy.runner import AgyRunner
from feishu_agent.agy.runtime_info import (
    DEFAULT_ACCOUNT_SETTING_KEY,
    AgyRuntimeInfoService,
    UsageBucket,
    UsageGroup,
    UsageReport,
    read_account_labels,
)
from feishu_agent.bridge.orchestrator import BridgeOrchestrator
from feishu_agent.config import Settings
from feishu_agent.exceptions import FeishuAgentError
from feishu_agent.models import (
    AgyStreamEvent,
    AgyTurnResult,
    CardActionEvent,
    IncomingMessage,
)
from feishu_agent.storage.store import StateStore


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content") or "")
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


def _card_title(card: dict[str, Any]) -> str:
    return str(card.get("header", {}).get("title", {}).get("content") or "")


def _make_executable(path: Path, body: str = "#!/usr/bin/env bash\nexit 0\n") -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_msg(
    text: str,
    *,
    event_id: str,
    message_id: str,
    chat_id: str = "oc_chat_acct",
    chat_type: str = "p2p",
    sender_open_id: str = "ou_owner_1",
) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=message_id,
        chat_id=chat_id,
        chat_type=chat_type,  # type: ignore[arg-type]
        sender_open_id=sender_open_id,
        msg_type="text",
        text=text,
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


class _RecordingRunner:
    """Fake runner capturing the resolved `binary` passed to `run_turn`."""

    def __init__(self, *, block_on_turn: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.block_on_turn = block_on_turn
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
        **extra: Any,
    ) -> AgyTurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "workspace_path": workspace_path,
                "conversation_id": conversation_id,
                "model": model,
                "binary": binary,
                "extra": extra,
            }
        )
        self.started.set()
        if on_event is not None:
            maybe = on_event(
                AgyStreamEvent(
                    event_type="tool_call",
                    conversation_id=conversation_id or "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                    text="run_command: echo hi",
                    step_type="TOOL_CALL",
                    state="ACTIVE",
                    raw={"step_update": {"step_index": 1, "tool_name": "run_command", "state": "ACTIVE"}},
                )
            )
            if asyncio.iscoroutine(maybe):
                await maybe
        if self.block_on_turn:
            await self.release.wait()
        return AgyTurnResult(
            conversation_id=conversation_id or "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            status="SUCCESS",
            response=f"reply via {binary}",
            duration_seconds=1.2,
        )


def _setup_multi_account_env(
    tmp_path: Path,
    test_settings: Settings,
) -> tuple[Settings, Path, Path]:
    bin_dir = tmp_path / "local_bin"
    bin_dir.mkdir()
    agy_bin = _make_executable(bin_dir / "agy")
    _make_executable(bin_dir / "agy2")
    _make_executable(bin_dir / "agy3")
    _make_executable(bin_dir / "agy-profile")  # must be ignored by discovery
    _make_executable(bin_dir / "not-agy")  # must be ignored

    labels_file = tmp_path / "account-labels.env"
    labels_file.write_text(
        '# comment\nagy1=acct_primary\nagy2="acct_secondary"\n',
        encoding="utf-8",
    )

    updated_settings = test_settings.model_copy(
        update={
            "agy": test_settings.agy.model_copy(
                update={"binary": str(agy_bin)}
            )
        }
    )
    return updated_settings, bin_dir, labels_file


class _MultiAccountStubRuntimeInfo(AgyRuntimeInfoService):
    """Deterministic multi-account runtime info with canned per-account usage."""

    def __init__(
        self,
        settings: Settings,
        *,
        account_labels_path: Path,
        profile_bin_dirs: list[Path],
        fail_account: str | None = None,
    ) -> None:
        super().__init__(
            settings,
            account_labels_path=account_labels_path,
            profile_bin_dirs=profile_bin_dirs,
        )
        self.fail_account = fail_account
        self.usage_queries: list[str] = []

    def get_usage_for_account(self, account: Any) -> UsageReport:
        self.usage_queries.append(account.name)
        if self.fail_account and account.name == self.fail_account:
            raise FeishuAgentError(f"auth expired for {account.name}")
        pct_map = {"agy": 28, "agy2": 34, "agy3": 100}
        pct = pct_map.get(account.name, 75)
        return UsageReport(
            groups=[
                UsageGroup(
                    name="Gemini Models",
                    buckets=[
                        UsageBucket(
                            name="Weekly Limit Remaining",
                            remaining_fraction=pct / 100.0,
                            remaining_percent=pct,
                            reset_time_local="2026-12-20 21:59 CST",
                        )
                    ],
                )
            ],
            fetched_at="2026-12-19 10:15:00 CST",
            account_name=account.name,
            account_label=account.label,
        )


def test_account_discovery_labels_and_resolution(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    settings, bin_dir, labels_file = _setup_multi_account_env(tmp_path, test_settings)

    labels = read_account_labels(labels_file)
    assert labels == {"agy1": "acct_primary", "agy2": "acct_secondary"}

    svc = AgyRuntimeInfoService(
        settings,
        account_labels_path=labels_file,
        profile_bin_dirs=[bin_dir],
    )
    accounts = svc.list_accounts()
    assert [a.name for a in accounts] == ["agy", "agy2", "agy3"]
    assert accounts[0].label == "acct_primary"
    assert accounts[0].compact_label == "agy (acct_primary)"
    assert "agy1" in accounts[0].aliases
    assert accounts[1].label == "acct_secondary"
    assert accounts[2].label == ""

    # Resolution by name, alias, numeric index, and label
    assert svc.resolve_account_choice("agy").name == "agy"
    assert svc.resolve_account_choice("agy1").name == "agy"
    assert svc.resolve_account_choice("1").name == "agy"
    assert svc.resolve_account_choice("acct_primary").name == "agy"
    assert svc.resolve_account_choice("agy2").name == "agy2"
    assert svc.resolve_account_choice("2").name == "agy2"
    assert svc.resolve_account_choice("acct_secondary").name == "agy2"
    assert svc.resolve_account_choice("agy3").name == "agy3"
    assert svc.resolve_account_choice("3").name == "agy3"

    # Reject unknown / arbitrary command names
    with pytest.raises(FeishuAgentError, match="未找到"):
        svc.resolve_account_choice("/bin/sh")
    with pytest.raises(FeishuAgentError, match="未找到"):
        svc.resolve_account_choice("agy99")


def test_store_account_override_migration_and_runtime_settings(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Seed a legacy database without account_override or runtime_settings
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE chat_sessions (
            chat_id TEXT PRIMARY KEY,
            workspace_name TEXT NOT NULL,
            doc_alias TEXT NOT NULL,
            agy_conversation_id TEXT,
            model_override TEXT,
            auto_approve_mode TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO chat_sessions VALUES ('oc_old', 'notes', '', 'conv-1', NULL, NULL, '2026-12-18T00:00:00Z')"
    )
    conn.commit()
    conn.close()

    store = StateStore(db_path)
    try:
        old_sess = store.get_session("oc_old")
        assert old_sess is not None
        assert old_sess.account_override is None

        store.upsert_session(old_sess.model_copy(update={"account_override": "agy2"}))
        reloaded = store.get_session("oc_old")
        assert reloaded is not None
        assert reloaded.account_override == "agy2"

        assert store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) is None
        store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, "agy3")
        assert store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) == "agy3"
        store.set_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY, None)
        assert store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) is None
    finally:
        store.close()


def test_agy_runner_executes_overridden_binary(
    tmp_path: Path,
    tmp_workspace: Path,
    test_settings: Settings,
) -> None:
    script = tmp_path / "agy2"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        'print(json.dumps({"event": "result", "conversation_id": "conv-agy2", "result": {"status": "SUCCESS", "response": "hello from agy2", "duration_seconds": 0.2}}))\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    runner = AgyRunner(test_settings)
    cmd = runner.build_command(prompt="ping", binary=str(script))
    assert cmd[0] == str(script)

    result = asyncio.run(
        runner.run_turn(
            prompt="ping",
            workspace_path=tmp_workspace,
            binary=str(script),
        )
    )
    assert result.response == "hello from agy2"
    assert result.conversation_id == "conv-agy2"


def test_account_hot_switch_commands_and_card_displays(
    tmp_path: Path,
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: Any,
) -> None:
    settings, bin_dir, labels_file = _setup_multi_account_env(tmp_path, test_settings)
    runtime_info = _MultiAccountStubRuntimeInfo(
        settings,
        account_labels_path=labels_file,
        profile_bin_dirs=[bin_dir],
    )
    runner = _RecordingRunner()
    orch = BridgeOrchestrator(
        settings=settings,
        client=fake_feishu_client,
        docs_service=_DummyDocsService(),
        agy_runner=runner,
        store=state_store,
        prompt_builder=PromptBuilder(settings),
        runtime_info=runtime_info,
    )

    async def _scenario() -> None:
        await orch.start()
        try:
            # 1. `/account` lists all 3 accounts and shows active default `agy (acct_primary)`
            await orch.handle_message(_make_msg("/account", event_id="ev_1", message_id="m_1"))
            acct_card = fake_feishu_client.sent_messages[-1]["card"]
            acct_md = _card_md(acct_card)
            assert "agy` (`acct_primary`)" in acct_md
            assert "agy2` (`acct_secondary`)" in acct_md
            assert "`agy3`" in acct_md
            assert "config.yaml 全局默认" in acct_md

            # 2. Run a turn on default account -> binary is `agy`, cards show `账号：agy (acct_primary)`
            await orch.handle_message(_make_msg("hello 1", event_id="ev_2", message_id="m_2"))
            assert runner.calls[-1]["binary"] == str(bin_dir / "agy")
            assert "Active Agy Account: `agy (acct_primary)`" in runner.calls[-1]["prompt"]
            # Thinking card sent first, then final result card updated/sent
            thinking_card = fake_feishu_client.sent_messages[-1]["card"]
            assert "账号：`agy (acct_primary)`" in _card_md(thinking_card)
            final_card = fake_feishu_client.updated_cards[-1]["card"]
            assert "账号：`agy (acct_primary)`" in _card_md(final_card)
            conv_id_before = state_store.get_session("oc_chat_acct").agy_conversation_id  # type: ignore[union-attr]
            assert conv_id_before == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

            # 3. Hot-switch current conversation to `agy2` via `/account agy2` (preserves conversation_id)
            await orch.handle_message(_make_msg("/account agy2", event_id="ev_3", message_id="m_3"))
            sw_card = fake_feishu_client.sent_messages[-1]["card"]
            assert "已热切换当前对话账号" in _card_title(sw_card)
            assert "agy2" in _card_md(sw_card)
            sess_after = state_store.get_session("oc_chat_acct")
            assert sess_after is not None
            assert sess_after.account_override == "agy2"
            assert sess_after.agy_conversation_id == conv_id_before

            # 4. Next turn executes `agy2` binary on the SAME conversation and displays `agy2 (acct_secondary)`
            await orch.handle_message(_make_msg("hello 2", event_id="ev_4", message_id="m_4"))
            assert runner.calls[-1]["binary"] == str(bin_dir / "agy2")
            assert runner.calls[-1]["conversation_id"] == conv_id_before
            assert "Active Agy Account: `agy2 (acct_secondary)`" in runner.calls[-1]["prompt"]
            final_card2 = fake_feishu_client.updated_cards[-1]["card"]
            assert "账号：`agy2 (acct_secondary)`" in _card_md(final_card2)

            # 5. `/status` and `/context` show `agy2 (acct_secondary)` with source `当前会话覆盖`
            await orch.handle_message(_make_msg("/status", event_id="ev_5", message_id="m_5"))
            status_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
            assert "当前账号" in status_md
            assert "agy2` (`acct_secondary`)" in status_md
            assert "当前会话覆盖" in status_md

            await orch.handle_message(_make_msg("/context", event_id="ev_6", message_id="m_6"))
            ctx_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
            assert "当前账号" in ctx_md
            assert "agy2` (`acct_secondary`)" in ctx_md

            # 6. `/usage` queries active session account (`agy2`), `/usage agy3` queries `agy3`, `/usage all` queries all
            await orch.handle_message(_make_msg("/usage", event_id="ev_7", message_id="m_7"))
            assert runtime_info.usage_queries[-1] == "agy2"
            u_card = fake_feishu_client.sent_messages[-1]["card"]
            assert "agy2 (acct_secondary)" in _card_title(u_card)
            assert "34%" in _card_md(u_card)

            await orch.handle_message(_make_msg("/usage agy3", event_id="ev_8", message_id="m_8"))
            assert runtime_info.usage_queries[-1] == "agy3"
            u3_card = fake_feishu_client.sent_messages[-1]["card"]
            assert "agy3" in _card_title(u3_card)
            assert "100%" in _card_md(u3_card)

            await orch.handle_message(_make_msg("/usage all", event_id="ev_9", message_id="m_9"))
            all_card = fake_feishu_client.sent_messages[-1]["card"]
            all_md = _card_md(all_card)
            assert "共 3 个" in _card_title(all_card)
            assert "28%" in all_md and "34%" in all_md and "100%" in all_md
            assert "agy2` (`acct_secondary`)** ✅ ***(当前对话)***" in all_md

            # 7. Global default switch `/account default agy3` affects new chats immediately
            await orch.handle_message(_make_msg("/account default agy3", event_id="ev_10", message_id="m_10"))
            assert state_store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) == "agy3"

            # New chat inherits `agy3` immediately
            await orch.handle_message(
                _make_msg("hello from chat 2", event_id="ev_11", message_id="m_11", chat_id="oc_chat_2")
            )
            assert runner.calls[-1]["binary"] == str(bin_dir / "agy3")
            assert "账号：`agy3`" in _card_md(fake_feishu_client.updated_cards[-1]["card"])

            # Existing overridden chat keeps `agy2` until `/account reset`
            await orch.handle_message(_make_msg("/account reset", event_id="ev_12", message_id="m_12"))
            assert state_store.get_session("oc_chat_acct").account_override is None  # type: ignore[union-attr]
            await orch.handle_message(_make_msg("hello 3", event_id="ev_13", message_id="m_13"))
            assert runner.calls[-1]["binary"] == str(bin_dir / "agy3")

            # Reset global default back to config.yaml (`agy`)
            await orch.handle_message(_make_msg("/account default reset", event_id="ev_14", message_id="m_14"))
            assert state_store.get_runtime_setting(DEFAULT_ACCOUNT_SETTING_KEY) is None
            await orch.handle_message(_make_msg("hello 4", event_id="ev_15", message_id="m_15"))
            assert runner.calls[-1]["binary"] == str(bin_dir / "agy")
        finally:
            await orch.stop()

    asyncio.run(_scenario())


def test_account_card_button_callback_and_oob_while_running(
    tmp_path: Path,
    test_settings: Settings,
    state_store: StateStore,
    fake_feishu_client: Any,
) -> None:
    settings, bin_dir, labels_file = _setup_multi_account_env(tmp_path, test_settings)
    runtime_info = _MultiAccountStubRuntimeInfo(
        settings,
        account_labels_path=labels_file,
        profile_bin_dirs=[bin_dir],
        fail_account="agy2",
    )
    runner = _RecordingRunner(block_on_turn=True)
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
            # Start a long-running turn on chat 1
            turn_task = asyncio.create_task(
                orch.handle_message(_make_msg("long task", event_id="ev_long", message_id="m_long"))
            )
            await asyncio.wait_for(runner.started.wait(), timeout=3.0)

            # `/account agy3` runs out-of-band without waiting for `turn_task`
            await asyncio.wait_for(
                orch.handle_message(_make_msg("/user agy3", event_id="ev_oob", message_id="m_oob")),
                timeout=3.0,
            )
            assert state_store.get_session("oc_chat_acct").account_override == "agy3"  # type: ignore[union-attr]

            # `/usage all` handles one failing account (`agy2`) gracefully while still showing `agy` and `agy3`
            await asyncio.wait_for(
                orch.handle_message(_make_msg("/usage all", event_id="ev_uall", message_id="m_uall")),
                timeout=3.0,
            )
            uall_md = _card_md(fake_feishu_client.sent_messages[-1]["card"])
            assert "auth expired for agy2" in uall_md
            assert "100%" in uall_md

            # 1-tap card button callback switches account and refreshes `/account` card
            resp = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    action_value={
                        "action": "switch_account",
                        "account": "agy2",
                        "session_key": "oc_chat_acct",
                        "requester_open_id": "ou_owner_1",
                        "source_card": "accounts",
                    },
                )
            )
            assert resp["toast"]["type"] == "success"
            assert "card" in resp
            assert state_store.get_session("oc_chat_acct").account_override == "agy2"  # type: ignore[union-attr]

            # Clicking from `/usage all` keeps the quota card intact (toast only)
            resp_u = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    action_value={
                        "action": "switch_account",
                        "account": "agy",
                        "session_key": "oc_chat_acct",
                        "requester_open_id": "ou_owner_1",
                        "source_card": "usage_all",
                    },
                )
            )
            assert resp_u["toast"]["type"] == "success"
            assert "card" not in resp_u
            assert state_store.get_session("oc_chat_acct").account_override == "agy"  # type: ignore[union-attr]

            # Wrong requester is rejected
            resp_denied = orch.handle_card_action_sync(
                CardActionEvent(
                    operator_open_id="ou_owner_1",
                    action_value={
                        "action": "switch_account",
                        "account": "agy3",
                        "session_key": "oc_chat_acct",
                        "requester_open_id": "ou_someone_else",
                    },
                )
            )
            assert resp_denied["toast"]["type"] == "error"

            runner.release.set()
            await asyncio.wait_for(turn_task, timeout=3.0)
        finally:
            await orch.stop()

    asyncio.run(_scenario())
