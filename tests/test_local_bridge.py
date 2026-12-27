"""Tests for loopback local-bridge HTTP endpoints and `BridgeOrchestrator.submit_local_message()`."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import Client

from feishu_agent.agy.conversations import LocalConversationsService, TmuxAgyPane
from feishu_agent.bridge.orchestrator import BridgeOrchestrator, _ActiveSwarmSession
from feishu_agent.config import ConversationsConfig, SecretsConfig, Settings
from feishu_agent.exceptions import AgyCancelledError, FeishuAPIError
from feishu_agent.feishu.cards import (
    DEFAULT_WEB_PROMPT_SOURCE_LABEL,
    MAX_CARD_TABLES,
    MAX_WEB_PROMPT_CARD_CHARS,
    MAX_WEB_PROMPT_SOURCE_LABEL_CHARS,
    build_web_prompt_card,
    count_card_tables,
)
from feishu_agent.mcp_server import (
    EmbeddedMcpHttpServer,
    compute_local_bridge_token,
    create_mcp_http_app,
    create_mcp_server,
)
from feishu_agent.models import AgyStreamEvent, AgyTurnResult, ChatSession, IncomingMessage
from feishu_agent.storage.store import StateStore, iso_utc


class _DummyDocsService:
    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def execute_approved_action(self, approval: Any) -> dict[str, Any]:
        return {"ok": True}


class _ScriptedRunner:
    """Thread/loop-friendly async stub AgyRunner recording calls and events."""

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
        on_event: Any = None,
        cancel_event: asyncio.Event | None = None,
        allow_slash_commands: bool = False,
        binary: str | None = None,
    ) -> AgyTurnResult:
        call = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
            "on_event": on_event,
            "cancel_event": cancel_event,
            "allow_slash_commands": allow_slash_commands,
            "binary": binary,
        }
        self.calls.append(call)
        return await self._handler(**call)


def _with_secret_and_feishu(
    settings: Settings,
    *,
    app_secret: str = "test_bridge_secret_xyz",
    **feishu_overrides: Any,
) -> Settings:
    merged_feishu = {
        "require_group_mention": False,
        "completion_notify_mode": "new_card",
        "recall_progress_card": False,
        "notify_min_seconds": 0.0,
        **feishu_overrides,
    }
    return settings.model_copy(
        update={
            "secrets": SecretsConfig(
                app_id=settings.secrets.app_id or "cli_test_app",
                app_secret=app_secret,
            ),
            "feishu": settings.feishu.model_copy(update=merged_feishu),
        }
    )


def _auth_headers(app_secret: str = "test_bridge_secret_xyz") -> dict[str, str]:
    expected = hashlib.sha256(f"feishu-local-bridge:{app_secret}".encode()).hexdigest()
    assert compute_local_bridge_token(app_secret) == expected
    return {"X-Feishu-Agent-Token": expected}


def _card_title(msg: dict[str, Any]) -> str:
    return str(msg.get("card", {}).get("header", {}).get("title", {}).get("content", ""))


def _card_md(card: dict[str, Any]) -> str:
    return "\n".join(
        str(el.get("content", ""))
        for el in card.get("body", {}).get("elements", [])
        if el.get("tag") == "markdown"
    )


@contextmanager
def _running_bridge(
    settings: Settings,
    client: Any,
    runner: Any,
    store: StateStore,
    *,
    conversations_service: LocalConversationsService | None = None,
) -> Iterator[tuple[BridgeOrchestrator, asyncio.AbstractEventLoop, EmbeddedMcpHttpServer]]:
    """Spin up `BridgeOrchestrator` on its own thread + `EmbeddedMcpHttpServer` on ephemeral loopback port."""
    orch = BridgeOrchestrator(
        settings=settings,
        client=client,
        docs_service=_DummyDocsService(),
        agy_runner=runner,
        store=store,
        conversations_service=conversations_service,
    )
    orch_loop = asyncio.new_event_loop()
    ready_evt = threading.Event()

    def _run_loop() -> None:
        asyncio.set_event_loop(orch_loop)
        orch_loop.run_until_complete(orch.start())
        orch_loop.call_soon(ready_evt.set)
        try:
            orch_loop.run_forever()
        finally:
            orch_loop.close()

    orch_thread = threading.Thread(target=_run_loop, name="test-orch-loop", daemon=True)
    orch_thread.start()
    assert ready_evt.wait(timeout=5.0), "Orchestrator loop failed to start"

    server = EmbeddedMcpHttpServer(
        settings,
        docs_service=_DummyDocsService(),
        store=store,
        conversations_service=conversations_service,
        orchestrator=orch,
        orchestrator_loop=orch_loop,
        host="127.0.0.1",
        port=0,
        path="/mcp",
        stateless=True,
    )
    server.start()
    try:
        yield orch, orch_loop, server
    finally:
        server.stop()
        if orch_loop.is_running():
            stop_fut = asyncio.run_coroutine_threadsafe(orch.stop(), orch_loop)
            stop_fut.result(timeout=5.0)
            orch_loop.call_soon_threadsafe(orch_loop.stop)
        orch_thread.join(timeout=5.0)


def _wait_until(predicate: Any, *, timeout: float = 5.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("Condition was not met before timeout")


# ======================================================================
# 1. `build_web_prompt_card` Card Builder Tests
# ======================================================================
def test_build_web_prompt_card_basic_truncation_and_table_limit() -> None:
    card = build_web_prompt_card("帮我看一下 unit tests")
    assert card["schema"] == "2.0"
    assert card["header"]["title"]["content"] == "💻 来自 Agent Monitor"
    assert "帮我看一下 unit tests" in _card_md(card)
    assert "💻 来自 Agent Monitor" in card["config"]["summary"]["content"]

    # Very long prompt truncates cleanly well under Feishu's 30KB Card 2.0 payload limit
    long_text = "测试长文本" * 5_000
    long_card = build_web_prompt_card(long_text)
    md = _card_md(long_card)
    assert len(md) <= MAX_WEB_PROMPT_CARD_CHARS + 200
    assert "已截断显示" in md
    assert len(json.dumps(long_card, ensure_ascii=False).encode("utf-8")) < 28_000

    # >5 Markdown tables inside user prompt are automatically downgraded to stay <= MAX_CARD_TABLES
    table_chunk = "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
    many_tables_card = build_web_prompt_card(table_chunk * 8)
    assert count_card_tables(many_tables_card) <= MAX_CARD_TABLES


def test_build_web_prompt_card_source_label_default_custom_and_clamping() -> None:
    # Backward compatibility: omitted, None, or whitespace falls back to Agent Monitor header
    for blank in (None, "", "   \n\t  "):
        card = build_web_prompt_card("ping", source_label=blank)
        assert card["header"]["title"]["content"] == DEFAULT_WEB_PROMPT_SOURCE_LABEL
        assert DEFAULT_WEB_PROMPT_SOURCE_LABEL in card["config"]["summary"]["content"]

    # Custom source_label normalizes embedded newlines and renders in both title and summary
    custom = build_web_prompt_card("请同步测试结果", source_label="🤖 来自会话\n  master-topic  ")
    assert custom["header"]["title"]["content"] == "🤖 来自会话 master-topic"
    assert "🤖 来自会话 master-topic" in custom["config"]["summary"]["content"]
    assert "请同步测试结果" in _card_md(custom)

    # Overly long source_label is cleanly clamped
    long_label = "🤖 来自会话 " + ("x" * 200)
    clamped = build_web_prompt_card("hello", source_label=long_label)
    rendered_title = clamped["header"]["title"]["content"]
    assert len(rendered_title) <= MAX_WEB_PROMPT_SOURCE_LABEL_CHARS
    assert rendered_title.endswith("…")


# ======================================================================
# 2. Loopback IP, Secret, Token & Input Validation Guards
# ======================================================================
async def test_local_bridge_loopback_ip_secret_and_token_guards(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    settings = _with_secret_and_feishu(test_settings, app_secret="sec_guard_123")
    runner = _ScriptedRunner(
        lambda **_: AgyTurnResult(conversation_id="c1", status="SUCCESS", response="ok")
    )
    orch = BridgeOrchestrator(settings, fake_feishu_client, _DummyDocsService(), runner, state_store)
    await orch.start()
    try:
        app = create_mcp_http_app(
            settings,
            docs_service=_DummyDocsService(),
            store=state_store,
            orchestrator=orch,
            orchestrator_loop=asyncio.get_running_loop(),
        )
        headers = _auth_headers("sec_guard_123")

        # Non-loopback IP -> 403 on all routes even with valid token
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("192.168.1.50", 54321)),
            base_url="http://127.0.0.1:8766",
        ) as remote_client:
            for method, path, body in (
                ("GET", "/api/local/sessions/state", None),
                ("POST", "/api/local/sessions/send", {"chat_id": "oc_1", "text": "hi"}),
                ("POST", "/api/local/sessions/cancel", {"chat_id": "oc_1"}),
                ("POST", "/api/local/sessions/queue", {"chat_id": "oc_1", "action": "clear"}),
            ):
                resp = await remote_client.request(method, path, json=body, headers=headers)
                assert resp.status_code == 403
                assert resp.json()["ok"] is False

        # Allowed loopback forms (127.0.0.1, ::1, ::ffff:127.0.0.1) -> 200 with valid token
        for ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=(ip, 50000)),
                base_url="http://127.0.0.1:8766",
            ) as local_client:
                resp = await local_client.get("/api/local/sessions/state", headers=headers)
                assert resp.status_code == 200
                assert resp.json()["ok"] is True

        # Missing or wrong token -> 401
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50001)),
            base_url="http://127.0.0.1:8766",
        ) as local_client:
            r_missing = await local_client.get("/api/local/sessions/state")
            assert r_missing.status_code == 401
            r_wrong = await local_client.get(
                "/api/local/sessions/state",
                headers={"X-Feishu-Agent-Token": "0" * 64},
            )
            assert r_wrong.status_code == 401

            # Validation errors -> 400
            assert (
                await local_client.post(
                    "/api/local/sessions/send",
                    json={"chat_id": "", "text": "hi"},
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await local_client.post(
                    "/api/local/sessions/send",
                    json={"chat_id": "oc_1", "text": "   "},
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await local_client.post(
                    "/api/local/sessions/send",
                    json={"chat_id": "oc_1", "text": "hi", "mode": "invalid"},
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await local_client.post(
                    "/api/local/sessions/cancel",
                    json={},
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await local_client.post(
                    "/api/local/sessions/queue",
                    json={"chat_id": "oc_1", "action": "bogus"},
                    headers=headers,
                )
            ).status_code == 400
            assert (
                await local_client.post(
                    "/api/local/sessions/queue",
                    json={"chat_id": "oc_1", "action": "remove"},
                    headers=headers,
                )
            ).status_code == 400

        # Empty FEISHU_APP_SECRET -> 503
        empty_secret_settings = _with_secret_and_feishu(test_settings, app_secret="")
        empty_app = create_mcp_http_app(
            empty_secret_settings,
            docs_service=_DummyDocsService(),
            store=state_store,
            orchestrator=orch,
            orchestrator_loop=asyncio.get_running_loop(),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=empty_app, client=("127.0.0.1", 50002)),
            base_url="http://127.0.0.1:8766",
        ) as local_client:
            r_empty = await local_client.get("/api/local/sessions/state", headers=headers)
            assert r_empty.status_code == 503

        # No orchestrator attached -> 503 after passing loopback + token check
        no_orch_app = create_mcp_http_app(
            settings,
            docs_service=_DummyDocsService(),
            store=state_store,
            orchestrator=None,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=no_orch_app, client=("127.0.0.1", 50003)),
            base_url="http://127.0.0.1:8766",
        ) as local_client:
            r_no_orch = await local_client.get("/api/local/sessions/state", headers=headers)
            assert r_no_orch.status_code == 503
    finally:
        await orch.stop()


# ======================================================================
# 3. End-to-End Loopback HTTP: P2P & Thread Ordering, Non-Blocking Send
# ======================================================================
def test_local_bridge_send_p2p_and_thread_card_ordering_and_non_blocking(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn_started = threading.Event()
    release_turn = threading.Event()
    observed_card_count_at_turn_start: list[tuple[str, list[str]]] = []

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        prompt_titles = [_card_title(m) for m in fake_feishu_client.sent_messages]
        observed_card_count_at_turn_start.append((kwargs["prompt"], prompt_titles))
        turn_started.set()
        while not release_turn.is_set():
            await asyncio.sleep(0.01)
        return AgyTurnResult(
            conversation_id="conv_local_1",
            status="SUCCESS",
            response="已收到并处理完成！",
            duration_seconds=1.2,
        )

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_e2e_1",
        allowed_open_ids=["ou_owner_1"],
    )
    runner = _ScriptedRunner(_handler)
    headers = _auth_headers("sec_e2e_1")

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (_orch, _loop, srv):
        # /healthz reports local_bridge=True
        health = httpx.get(srv.health_url, timeout=3.0)
        assert health.status_code == 200
        assert health.json()["local_bridge"] is True

        # --- Case A: P2P non-thread chat ---
        t0 = time.monotonic()
        resp = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_p2p_demo", "text": "从 Agent Monitor 发来的 P2P 消息"},
            headers=headers,
            timeout=5.0,
        )
        elapsed = time.monotonic() - t0
        assert resp.status_code == 200
        assert elapsed < 2.0  # returned immediately without awaiting release_turn!
        body = resp.json()
        assert body == {
            "ok": True,
            "chat_id": "oc_p2p_demo",
            "delivery": "feishu_bridge",
            "queued": False,
            "queue_length": 0,
            "steered": False,
            "item_id": None,
        }

        assert turn_started.wait(timeout=3.0)
        # While turn is running, state reports oc_p2p_demo as running
        st = httpx.get(f"{srv.base_url}/api/local/sessions/state", headers=headers, timeout=3.0)
        assert st.status_code == 200
        assert "oc_p2p_demo" in st.json()["running_chat_ids"]
        assert st.json()["queues"] == {}

        # Release turn and wait for final card
        release_turn.set()
        _wait_until(
            lambda: any(
                m["chat_id"] == "oc_p2p_demo" and _card_title(m).startswith("✅")
                for m in fake_feishu_client.sent_messages
            )
        )

        p2p_msgs = [m for m in fake_feishu_client.sent_messages if m["chat_id"] == "oc_p2p_demo"]
        titles = [_card_title(m) for m in p2p_msgs]
        assert titles[0] == "💻 来自 Agent Monitor"
        assert titles[1].startswith("🤖")
        assert titles[2].startswith("✅")
        assert all(m["reply_in_thread"] is False for m in p2p_msgs)
        assert all(m["reply_to_message_id"] is None for m in p2p_msgs)
        assert "从 Agent Monitor 发来的 P2P 消息" in _card_md(p2p_msgs[0]["card"])
        # Confirm web prompt card was ALREADY posted before agy_runner.run_turn started
        assert observed_card_count_at_turn_start[0][1][0] == "💻 来自 Agent Monitor"

        # --- Case B: Group thread session (`oc_grp_1::thread::om_anchor_99`) ---
        turn_started.clear()
        release_turn.clear()
        resp_thr = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={
                "chat_id": "oc_grp_1::thread::om_anchor_99",
                "text": "话题里的 Agent Monitor 追问",
            },
            headers=headers,
            timeout=5.0,
        )
        assert resp_thr.status_code == 200
        assert resp_thr.json()["chat_id"] == "oc_grp_1::thread::om_anchor_99"
        assert resp_thr.json()["delivery"] == "feishu_bridge"
        assert turn_started.wait(timeout=3.0)
        release_turn.set()
        _wait_until(
            lambda: any(
                m["chat_id"] == "oc_grp_1" and _card_title(m).startswith("✅")
                for m in fake_feishu_client.sent_messages
            )
        )

        thr_msgs = [m for m in fake_feishu_client.sent_messages if m["chat_id"] == "oc_grp_1"]
        thr_titles = [_card_title(m) for m in thr_msgs]
        assert thr_titles[0] == "💻 来自 Agent Monitor"
        assert thr_titles[1].startswith("🤖")
        assert thr_titles[2].startswith("✅")
        assert all(m["reply_in_thread"] is True for m in thr_msgs)
        assert all(m["reply_to_message_id"] == "om_anchor_99" for m in thr_msgs)

        # Persisted under the full thread session_key
        saved_sess = state_store.get_session("oc_grp_1::thread::om_anchor_99")
        assert saved_sess is not None
        assert saved_sess.agy_conversation_id == "conv_local_1"


# ======================================================================
# 4. Thread Anchor Reply Fallback & Non-Thread Group Chat Type
# ======================================================================
def test_local_bridge_thread_anchor_fallback_and_non_thread_group(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    orig_send_card = fake_feishu_client.send_card_message
    failed_once = False

    def _flaky_anchor_send(
        chat_id: str,
        card: dict[str, Any],
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        nonlocal failed_once
        if reply_in_thread and reply_to_message_id == "om_deleted_anchor" and not failed_once:
            failed_once = True
            raise FeishuAPIError("message withdrawn", code=230011)
        return orig_send_card(
            chat_id,
            card,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )

    fake_feishu_client.send_card_message = _flaky_anchor_send  # type: ignore[method-assign]
    state_store.set_runtime_setting("chat_type:oc_flat_group", "group")

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        return AgyTurnResult(conversation_id="conv_fb", status="SUCCESS", response="done")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_fb",
        allowed_open_ids=[],  # test empty allowed_open_ids fallback to ""
    )
    runner = _ScriptedRunner(_handler)
    headers = _auth_headers("sec_fb")

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (_orch, _loop, srv):
        r1 = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_grp_fb::thread::om_deleted_anchor", "text": "fallback test"},
            headers=headers,
            timeout=5.0,
        )
        assert r1.status_code == 200
        _wait_until(
            lambda: any(
                m["chat_id"] == "oc_grp_fb" and _card_title(m).startswith("✅")
                for m in fake_feishu_client.sent_messages
            )
        )
        fb_msgs = [m for m in fake_feishu_client.sent_messages if m["chat_id"] == "oc_grp_fb"]
        assert failed_once is True
        assert _card_title(fb_msgs[0]) == "💻 来自 Agent Monitor"
        # Fell back cleanly to top-level chat send
        assert fb_msgs[0]["reply_in_thread"] is False
        assert fb_msgs[0]["reply_to_message_id"] is None
        # Still saved session under the thread key
        assert state_store.get_session("oc_grp_fb::thread::om_deleted_anchor") is not None

        # Non-thread group chat uses persisted runtime_settings["chat_type:oc_flat_group"] == "group"
        r2 = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_flat_group", "text": "group chat msg"},
            headers=headers,
            timeout=5.0,
        )
        assert r2.status_code == 200
        _wait_until(
            lambda: any(
                m["chat_id"] == "oc_flat_group" and _card_title(m).startswith("✅")
                for m in fake_feishu_client.sent_messages
            )
        )
        assert any("Chat context: group" in c["prompt"] for c in runner.calls)


def test_local_bridge_transient_echo_failure_preserves_topic_thread(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    """RC4: Transient echo-card error on `_post_web_prompt_card` must NOT drop `reply_in_thread`."""
    orig_send_card = fake_feishu_client.send_card_message
    transient_hit = False

    def _transient_first_card(
        chat_id: str,
        card: dict[str, Any],
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str:
        nonlocal transient_hit
        if not transient_hit and _card_title({"card": card}) == "💻 来自 Agent Monitor":
            transient_hit = True
            raise FeishuAPIError("temporary 503 service unavailable", code=503)
        return orig_send_card(
            chat_id,
            card,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
        )

    fake_feishu_client.send_card_message = _transient_first_card  # type: ignore[method-assign]

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        return AgyTurnResult(conversation_id="conv_thr_keep", status="SUCCESS", response="仍在话题内回复")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_thr_keep",
        allowed_open_ids=["ou_owner_1"],
    )
    runner = _ScriptedRunner(_handler)
    headers = _auth_headers("sec_thr_keep")

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (_orch, _loop, srv):
        resp = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_grp_keep::thread::om_topic_root_7", "text": "话题内瞬断测试"},
            headers=headers,
            timeout=5.0,
        )
        assert resp.status_code == 200
        _wait_until(
            lambda: any(
                m["chat_id"] == "oc_grp_keep" and _card_title(m).startswith("✅")
                for m in fake_feishu_client.sent_messages
            )
        )
        assert transient_hit is True
        msgs = [m for m in fake_feishu_client.sent_messages if m["chat_id"] == "oc_grp_keep"]
        assert msgs
        # Both thinking and final reply cards stayed INSIDE the topic thread (never leaked to top-level chat!)
        assert all(m["reply_in_thread"] is True for m in msgs)
        assert all(m["reply_to_message_id"] == "om_topic_root_7" for m in msgs)
        assert any("仍在话题内回复" in _card_md(m["card"]) for m in msgs)


# ======================================================================
# 5. Queue Operations (`queue`, `remove`, `404`, `clear`, `steer`) & State
# ======================================================================
def test_local_bridge_queue_remove_clear_steer_and_unified_state(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn1_started = threading.Event()
    release_turn1 = threading.Event()
    steered_turn_done = threading.Event()
    executed_prompts: list[str] = []

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        prompt = kwargs["prompt"]
        cancel_event = kwargs["cancel_event"]
        on_event = kwargs["on_event"]
        executed_prompts.append(prompt)

        if "TURN_ONE" in prompt:
            if on_event is not None:
                await on_event(AgyStreamEvent(event_type="init", conversation_id="conv_q_1"))
            turn1_started.set()
            while not release_turn1.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    raise AgyCancelledError("cancelled by steer")
                await asyncio.sleep(0.01)
            return AgyTurnResult(conversation_id="conv_q_1", status="SUCCESS", response="T1 done")

        steered_turn_done.set()
        return AgyTurnResult(conversation_id="conv_q_1", status="SUCCESS", response="T2 done")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_queue",
        allowed_open_ids=["ou_owner_1"],
        queue_merge_messages=True,
    )
    runner = _ScriptedRunner(_handler)
    headers = _auth_headers("sec_queue")
    session_key = "oc_q_grp::thread::om_q_root"

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (orch, orch_loop, srv):
        # Start Turn 1
        r1 = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": session_key, "text": "TURN_ONE"},
            headers=headers,
            timeout=5.0,
        )
        assert r1.status_code == 200
        assert r1.json()["queued"] is False
        assert turn1_started.wait(timeout=3.0)

        # Queue 2 web messages while Turn 1 is running
        q1 = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": session_key, "text": "web_queued_1", "mode": "queue"},
            headers=headers,
            timeout=5.0,
        )
        assert q1.status_code == 200
        q1_data = q1.json()
        assert q1_data["queued"] is True
        assert q1_data["queue_length"] == 1
        assert q1_data["steered"] is False
        assert isinstance(q1_data["item_id"], str) and len(q1_data["item_id"]) > 0

        q2 = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": session_key, "text": "web_queued_2", "mode": "queue"},
            headers=headers,
            timeout=5.0,
        )
        assert q2.status_code == 200
        q2_data = q2.json()
        assert q2_data["queued"] is True
        assert q2_data["queue_length"] == 2
        assert q2_data["item_id"] != q1_data["item_id"]

        # Also enqueue a Feishu-originated message into the same unified session queue
        feishu_msg = IncomingMessage(
            event_id="evt_feishu_q3",
            message_id="om_feishu_q3",
            chat_id="oc_q_grp",
            chat_type="group",
            sender_open_id="ou_owner_1",
            msg_type="text",
            text="feishu_queued_3",
            root_id="om_q_root",
        )
        orch.submit_message_threadsafe(feishu_msg)
        _wait_until(
            lambda: len(
                httpx.get(
                    f"{srv.base_url}/api/local/sessions/state",
                    headers=headers,
                    timeout=3.0,
                )
                .json()["queues"]
                .get(session_key, [])
            )
            == 3
        )

        # Inspect unified GET /api/local/sessions/state
        state_resp = httpx.get(
            f"{srv.base_url}/api/local/sessions/state",
            headers=headers,
            timeout=3.0,
        )
        assert state_resp.status_code == 200
        state_data = state_resp.json()
        assert state_data["ok"] is True
        assert session_key in state_data["running_chat_ids"]
        assert state_data["swarm_chat_ids"] == []
        q_items = state_data["queues"][session_key]
        assert [it["text"] for it in q_items] == [
            "web_queued_1",
            "web_queued_2",
            "feishu_queued_3",
        ]
        assert [it["source"] for it in q_items] == ["web", "web", "feishu"]
        assert all(it["removable"] is True for it in q_items)
        for it in q_items:
            # Valid ISO-8601 timestamp
            datetime.fromisoformat(it["queued_at"])

        # Remove unknown item_id -> 404
        rm_404 = httpx.post(
            f"{srv.base_url}/api/local/sessions/queue",
            json={"chat_id": session_key, "action": "remove", "item_id": "nonexistent_id"},
            headers=headers,
            timeout=5.0,
        )
        assert rm_404.status_code == 404
        assert rm_404.json() == {"ok": False, "error": "Queued message not found"}

        # Remove web_queued_1 by item_id -> 200
        rm_ok = httpx.post(
            f"{srv.base_url}/api/local/sessions/queue",
            json={"chat_id": session_key, "action": "remove", "item_id": q1_data["item_id"]},
            headers=headers,
            timeout=5.0,
        )
        assert rm_ok.status_code == 200
        assert rm_ok.json() == {
            "ok": True,
            "action": "remove",
            "steered": False,
            "cleared": 0,
            "removed": True,
            "queue_length": 2,
        }

        # Clear remaining 2 items -> 200
        clr_ok = httpx.post(
            f"{srv.base_url}/api/local/sessions/queue",
            json={"chat_id": session_key, "action": "clear"},
            headers=headers,
            timeout=5.0,
        )
        assert clr_ok.status_code == 200
        assert clr_ok.json() == {
            "ok": True,
            "action": "clear",
            "steered": False,
            "cleared": 2,
            "removed": False,
            "queue_length": 0,
        }

        # Queue one item, then steer queue -> interrupts Turn 1 & runs queued item with conv_q_1
        q_next = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": session_key, "text": "QUEUED_THEN_STEERED", "mode": "queue"},
            headers=headers,
            timeout=5.0,
        )
        assert q_next.status_code == 200
        assert q_next.json()["queued"] is True

        steer_resp = httpx.post(
            f"{srv.base_url}/api/local/sessions/queue",
            json={"chat_id": session_key, "action": "steer"},
            headers=headers,
            timeout=5.0,
        )
        assert steer_resp.status_code == 200
        assert steer_resp.json()["ok"] is True
        assert steer_resp.json()["action"] == "steer"
        assert steer_resp.json()["steered"] is True

        assert steered_turn_done.wait(timeout=4.0)
        assert len(runner.calls) == 2
        assert "QUEUED_THEN_STEERED" in runner.calls[1]["prompt"]
        assert runner.calls[1]["conversation_id"] == "conv_q_1"


# ======================================================================
# 6. `mode="steer"` Direct Send, `POST /cancel`, and OOB Slash Command
# ======================================================================
def test_local_bridge_direct_steer_cancel_and_oob_command(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
) -> None:
    turn_a_started = threading.Event()
    turn_b_started = threading.Event()
    turn_c_started = threading.Event()
    turn_c_cancelled = threading.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        prompt = kwargs["prompt"]
        cancel_event = kwargs["cancel_event"]
        on_event = kwargs["on_event"]

        if "SLOW_A" in prompt:
            if on_event is not None:
                await on_event(AgyStreamEvent(event_type="init", conversation_id="conv_steer_1"))
            turn_a_started.set()
            while not (cancel_event and cancel_event.is_set()):
                await asyncio.sleep(0.01)
            raise AgyCancelledError("steered")

        if "URGENT_STEER_B" in prompt:
            turn_b_started.set()
            return AgyTurnResult(
                conversation_id="conv_steer_1",
                status="SUCCESS",
                response="urgent steer done",
            )

        if "SLOW_C" in prompt:
            turn_c_started.set()
            while not (cancel_event and cancel_event.is_set()):
                await asyncio.sleep(0.01)
            turn_c_cancelled.set()
            raise AgyCancelledError("cancelled")

        return AgyTurnResult(conversation_id="conv_steer_1", status="SUCCESS", response="ok")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_steer",
        allowed_open_ids=["ou_owner_1"],
    )
    runner = _ScriptedRunner(_handler)
    headers = _auth_headers("sec_steer")

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (_orch, _loop, srv):
        # Cancel idle chat -> cancelled: false
        idle_cancel = httpx.post(
            f"{srv.base_url}/api/local/sessions/cancel",
            json={"chat_id": "oc_idle"},
            headers=headers,
            timeout=5.0,
        )
        assert idle_cancel.status_code == 200
        assert idle_cancel.json() == {"ok": True, "cancelled": False}

        # Start SLOW_A
        httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_steer", "text": "SLOW_A"},
            headers=headers,
            timeout=5.0,
        )
        assert turn_a_started.wait(timeout=3.0)

        # Send OOB `/status` while SLOW_A is running -> replies without waiting for SLOW_A
        r_status = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_steer", "text": "/status"},
            headers=headers,
            timeout=5.0,
        )
        assert r_status.status_code == 200
        assert r_status.json()["queued"] is False
        _wait_until(
            lambda: any(
                "当前状态" in _card_title(m) or "状态" in _card_title(m)
                for m in fake_feishu_client.sent_messages
            )
        )

        # Send direct `mode="steer"` -> interrupts SLOW_A and runs URGENT_STEER_B
        r_steer = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_steer", "text": "URGENT_STEER_B", "mode": "steer"},
            headers=headers,
            timeout=5.0,
        )
        assert r_steer.status_code == 200
        s_data = r_steer.json()
        assert s_data["ok"] is True
        assert s_data["steered"] is True
        assert s_data["queued"] is False
        assert s_data["delivery"] == "feishu_bridge"
        assert turn_b_started.wait(timeout=3.0)

        # Wait for URGENT_STEER_B to finish completely
        _wait_until(
            lambda: "oc_steer"
            not in httpx.get(
                f"{srv.base_url}/api/local/sessions/state",
                headers=headers,
                timeout=3.0,
            ).json()["running_chat_ids"]
        )

        # Start SLOW_C and cancel via POST /api/local/sessions/cancel
        httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_steer", "text": "SLOW_C"},
            headers=headers,
            timeout=5.0,
        )
        assert turn_c_started.wait(timeout=3.0)

        r_cancel = httpx.post(
            f"{srv.base_url}/api/local/sessions/cancel",
            json={"chat_id": "oc_steer"},
            headers=headers,
            timeout=5.0,
        )
        assert r_cancel.status_code == 200
        assert r_cancel.json() == {"ok": True, "cancelled": True}
        assert turn_c_cancelled.wait(timeout=3.0)


# ======================================================================
# 7. Live ACP Swarm Follow-up, State Reporting, and Cancel
# ======================================================================
def test_local_bridge_live_acp_swarm_state_followup_and_cancel(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
) -> None:
    followup_called: list[tuple[str, str]] = []
    cancel_called = threading.Event()

    async def _dummy_runner(**_: Any) -> AgyTurnResult:
        return AgyTurnResult(conversation_id="c_sw", status="SUCCESS", response="ok")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_swarm",
        allowed_open_ids=["ou_owner_1"],
    )
    runner = _ScriptedRunner(_dummy_runner)
    headers = _auth_headers("sec_swarm")
    swarm_key = "oc_sw_grp::thread::om_sw_1"

    with _running_bridge(settings, fake_feishu_client, runner, state_store) as (orch, orch_loop, srv):
        # Register a stub live ACP Swarm session on orch_loop
        async def _setup_swarm() -> None:
            active = _ActiveSwarmSession(
                session_key=swarm_key,
                feishu_chat_id="oc_sw_grp",
                conversation_id="conv_sw_live_1",
                binary="agy",
                account_name="agy",
                account_label="agy",
                workspace_name="demo",
                workspace_path=tmp_path,
                doc_alias="",
                reply_in_thread=True,
                requester_open_id="ou_owner_1",
                client=object(),  # type: ignore[arg-type]
                started_at=time.monotonic(),
            )
            orch._active_swarm_sessions[swarm_key] = active

        async def _fake_followup(
            session_key: str,
            msg: IncomingMessage,
            *,
            arrival_seq: int | None = None,
        ) -> bool:
            followup_called.append((session_key, msg.text))
            return True

        async def _fake_cancel_swarm(active: _ActiveSwarmSession) -> None:
            orch._active_swarm_sessions.pop(active.session_key, None)
            cancel_called.set()

        orch._handle_swarm_followup = _fake_followup  # type: ignore[method-assign]
        orch._cancel_acp_swarm_session = _fake_cancel_swarm  # type: ignore[method-assign]
        asyncio.run_coroutine_threadsafe(_setup_swarm(), orch_loop).result(timeout=3.0)

        # GET /state reports swarm_key in both running_chat_ids and swarm_chat_ids
        st = httpx.get(f"{srv.base_url}/api/local/sessions/state", headers=headers, timeout=3.0)
        assert st.status_code == 200
        assert swarm_key in st.json()["running_chat_ids"]
        assert swarm_key in st.json()["swarm_chat_ids"]

        # POST /send routes directly to _handle_swarm_followup AFTER echoing web prompt card
        r_send = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": swarm_key, "text": "让 worker-2 顺便跑单测", "mode": "queue"},
            headers=headers,
            timeout=5.0,
        )
        assert r_send.status_code == 200
        assert r_send.json()["queued"] is False
        assert followup_called == [(swarm_key, "让 worker-2 顺便跑单测")]
        assert any(
            m["chat_id"] == "oc_sw_grp"
            and m["reply_in_thread"] is True
            and m["reply_to_message_id"] == "om_sw_1"
            and _card_title(m) == "💻 来自 Agent Monitor"
            for m in fake_feishu_client.sent_messages
        )

        # POST /cancel cancels the live ACP Swarm
        r_cancel = httpx.post(
            f"{srv.base_url}/api/local/sessions/cancel",
            json={"chat_id": swarm_key},
            headers=headers,
            timeout=5.0,
        )
        assert r_cancel.status_code == 200
        assert r_cancel.json() == {"ok": True, "cancelled": True}
        assert cancel_called.wait(timeout=3.0)


# ======================================================================
# 8. CLI Startup Wiring Order (`orch_thread` ready BEFORE `EmbeddedMcpHttpServer`)
# ======================================================================
def test_cli_cmd_run_starts_orchestrator_loop_before_embedded_mcp_server(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import feishu_agent.bridge.orchestrator as orch_mod
    import feishu_agent.cli as cli_mod
    import feishu_agent.feishu.client as client_mod
    import feishu_agent.feishu.ws_bridge as ws_mod
    import feishu_agent.mcp_server.server as mcp_mod

    settings = _with_secret_and_feishu(test_settings, app_secret="sec_cli_wire")
    lifecycle_events: list[str] = []
    captured: dict[str, Any] = {}

    class _FakeClient:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

    class _FakeOrch:
        def __init__(self, *_: Any, **__: Any) -> None:
            self._loop: asyncio.AbstractEventLoop | None = None

        async def start(self) -> None:
            self._loop = asyncio.get_running_loop()
            lifecycle_events.append("orch_start")

        async def stop(self) -> None:
            lifecycle_events.append("orch_stop")

        def submit_message_threadsafe(self, msg: Any) -> None:
            _ = msg

        def handle_card_action_sync(self, event: Any) -> dict[str, Any]:
            _ = event
            return {}

    class _FakeMcpServer:
        endpoint_url = "http://127.0.0.1:8766/mcp"

        def __init__(
            self,
            _settings: Settings,
            *,
            docs_service: Any = None,
            store: Any = None,
            orchestrator: Any = None,
            orchestrator_loop: asyncio.AbstractEventLoop | None = None,
            **__: Any,
        ) -> None:
            _ = (docs_service, store)
            captured["orchestrator"] = orchestrator
            captured["orchestrator_loop"] = orchestrator_loop

        def start(self) -> None:
            loop = captured["orchestrator_loop"]
            assert loop is not None and loop.is_running()
            assert "orch_start" in lifecycle_events
            lifecycle_events.append("mcp_start")

        def stop(self) -> None:
            lifecycle_events.append("mcp_stop")

    class _FakeWSBridge:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def start(self) -> None:
            lifecycle_events.append("ws_start")
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod, "load_settings", lambda _p: settings)
    monkeypatch.setattr(client_mod, "LarkFeishuClient", _FakeClient)
    monkeypatch.setattr(orch_mod, "BridgeOrchestrator", _FakeOrch)
    monkeypatch.setattr(mcp_mod, "EmbeddedMcpHttpServer", _FakeMcpServer)
    monkeypatch.setattr(ws_mod, "FeishuWSBridge", _FakeWSBridge)

    rc = cli_mod.cmd_run(None)
    assert rc == 0
    assert captured["orchestrator"] is not None
    assert captured["orchestrator_loop"] is not None
    assert lifecycle_events == [
        "orch_start",
        "mcp_start",
        "ws_start",
        "mcp_stop",
        "orch_stop",
    ]


# ======================================================================
# 9. Cross-Session `send_to_local_conversation` -> Feishu Bridge Routing
# ======================================================================
def _seed_transcript(brain_root: Path, conv_id: str, title: str) -> None:
    logs_dir = brain_root / conv_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-20T00:00:00Z",
            "content": f"<USER_REQUEST>\n{title}\n</USER_REQUEST>",
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-20T00:00:05Z",
            "content": "Ready.",
        },
    ]
    (logs_dir / "transcript.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )


def _extract_mcp_json(tool_result: Any) -> dict[str, Any]:
    if getattr(tool_result, "structured_content", None) is not None:
        return dict(tool_result.structured_content)
    return json.loads(tool_result.content[0].text)


async def test_send_to_local_conversation_in_process_feishu_bridge_queue_and_account_override(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from feishu_agent.agy import conversations as conv_mod

    cli_dir = tmp_path / "agy-cli"
    brain_root = cli_dir / "brain"
    brain_root.mkdir(parents=True)

    master_conv = "11111111-1111-4111-8111-111111111111"
    worker_conv = "22222222-2222-4222-8222-222222222222"
    _seed_transcript(brain_root, master_conv, "Master topic setup")
    _seed_transcript(brain_root, worker_conv, "Worker topic setup")

    fake_agy2 = tmp_path / "bin" / "agy2"
    fake_agy2.parent.mkdir(parents=True, exist_ok=True)
    fake_agy2.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_agy2.chmod(0o755)

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_cross_inproc",
        allowed_open_ids=["ou_owner_1"],
    ).model_copy(
        update={
            "agy": test_settings.agy.model_copy(update={"accounts": {"agy2": str(fake_agy2)}}),
            "conversations": ConversationsConfig(
                enabled=True,
                allow_send=True,
                app_data_dirs=[str(cli_dir)],
            ),
        }
    )

    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_1::thread::om_master_root",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=master_conv,
            topic_title="master-topic",
            topic_root_message_id="om_master_root",
            updated_at=iso_utc(),
        )
    )
    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_1::thread::om_worker_root",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=worker_conv,
            account_override="agy2",
            topic_title="worker-topic",
            topic_root_message_id="om_worker_root",
            updated_at=iso_utc(),
        )
    )
    master_turn = state_store.create_active_turn(
        chat_id="oc_grp_1::thread::om_master_root",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
        reply_to_message_id="om_master_root",
        reply_in_thread=True,
    )

    turn1_started = threading.Event()
    release_turn1 = threading.Event()

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        if "FIRST_TASK" in kwargs["prompt"]:
            turn1_started.set()
            while not release_turn1.is_set():
                await asyncio.sleep(0.01)
            return AgyTurnResult(
                conversation_id=worker_conv,
                status="SUCCESS",
                response="Worker finished task 1",
                duration_seconds=0.4,
            )
        return AgyTurnResult(
            conversation_id=worker_conv,
            status="SUCCESS",
            response="Worker finished task 2",
            duration_seconds=0.3,
        )

    runner = _ScriptedRunner(_handler)
    conv_svc = LocalConversationsService(settings, agy_runner=runner)
    monkeypatch.setattr(conv_svc, "_query_cli_conversations", lambda: [])
    monkeypatch.setattr(conv_svc, "_discover_tmux_panes", lambda: [])

    popen_called = False

    def _forbid_popen(*_: Any, **__: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Detached agy subprocess must NOT be spawned for Feishu-bound targets")

    monkeypatch.setattr(conv_mod.subprocess, "Popen", _forbid_popen)

    with _running_bridge(
        settings,
        fake_feishu_client,
        runner,
        state_store,
        conversations_service=conv_svc,
    ) as (
        _orch,
        _orch_loop,
        srv,
    ):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        # Exercise the real singleton Streamable HTTP `/mcp` server wired to the live orchestrator
        async with (
            streamable_http_client(srv.endpoint_url) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            # 1. delivery="auto" using short prefix routes via Feishu bridge
            r1 = await client.call_tool(
                "send_to_local_conversation",
                {
                    "conversation_id": worker_conv[:8],
                    "message": "FIRST_TASK: please run unit tests",
                    "turn_token": master_turn.turn_token,
                    "delivery": "auto",
                },
            )
            assert not r1.is_error
            d1 = _extract_mcp_json(r1)
            assert d1["conversation_id"] == worker_conv
            assert d1["short_id"] == worker_conv[:8]
            assert d1["delivery"] == "feishu_bridge"
            assert d1["status"] == "dispatched_feishu_bridge"
            assert d1["waited"] is False
            assert d1["target_chat_id"] == "oc_grp_1::thread::om_worker_root"
            assert d1["topic_title"] == "worker-topic"
            assert d1["mode"] == "queue"
            assert d1["queue_length"] == 0
            assert d1["source_label"] == "🤖 来自会话 master-topic"
            assert isinstance(d1["duration_seconds"], float)
            assert "Feishu bridge" in d1["message"]

            assert turn1_started.wait(timeout=3.0)

            # 2. delivery="async" while target is busy queues cleanly into target FIFO queue
            r2 = await client.call_tool(
                "send_to_local_conversation",
                {
                    "conversation_id": worker_conv,
                    "message": "SECOND_TASK: check coverage too",
                    "turn_token": master_turn.turn_token,
                    "delivery": "async",
                },
            )
            assert not r2.is_error
            d2 = _extract_mcp_json(r2)
            assert d2["delivery"] == "feishu_bridge"
            assert d2["status"] == "queued_feishu_bridge"
            assert d2["queued"] is True
            assert d2["queue_length"] == 1
            assert d2["target_chat_id"] == "oc_grp_1::thread::om_worker_root"
            assert d2["source_label"] == "🤖 来自会话 master-topic"

            release_turn1.set()
            _wait_until(lambda: len(runner.calls) == 2)
            _wait_until(
                lambda: any(
                    "Worker finished task 2" in _card_md(m.get("card", {}))
                    for m in fake_feishu_client.sent_messages
                )
            )

    assert popen_called is False
    # Target thread received echoed cross-session prompt cards + replies inside om_worker_root
    worker_msgs = [
        m
        for m in fake_feishu_client.sent_messages
        if m["chat_id"] == "oc_grp_1" and m["reply_to_message_id"] == "om_worker_root"
    ]
    assert worker_msgs
    assert all(m["reply_in_thread"] is True for m in worker_msgs)
    prompt_cards = [m for m in worker_msgs if _card_title(m) == "🤖 来自会话 master-topic"]
    assert len(prompt_cards) == 2
    assert "FIRST_TASK" in _card_md(prompt_cards[0]["card"])
    assert "SECOND_TASK" in _card_md(prompt_cards[1]["card"])

    # account_override ("agy2") preserved on execution and in store
    assert all(c["binary"] == str(fake_agy2) for c in runner.calls)
    assert all(c["conversation_id"] == worker_conv for c in runner.calls)
    saved_worker = state_store.get_session("oc_grp_1::thread::om_worker_root")
    assert saved_worker is not None and saved_worker.account_override == "agy2"

    # Audit log records feishu_bridge delivery details
    audits = state_store.list_recent_audit_logs(
        limit=10, chat_id="oc_grp_1::thread::om_master_root"
    )
    bridge_audits = [
        a for a in audits if a.action == "send_to_local_conversation" and a.status == "ok"
    ]
    assert len(bridge_audits) == 2
    assert all(a.detail["delivery"] == "feishu_bridge" for a in bridge_audits)
    assert all(
        a.detail["target_chat_id"] == "oc_grp_1::thread::om_worker_root" for a in bridge_audits
    )
    assert all(a.detail["source_label"] == "🤖 来自会话 master-topic" for a in bridge_audits)
    assert any(a.detail["queue_length"] == 1 for a in bridge_audits)


async def test_send_to_local_conversation_standalone_loopback_and_unreachable_fallback(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from feishu_agent.agy import conversations as conv_mod

    cli_dir = tmp_path / "agy-cli"
    brain_root = cli_dir / "brain"
    brain_root.mkdir(parents=True)

    caller_p2p_conv = "33333333-3333-4333-8333-333333333333"
    worker_conv = "44444444-4444-4444-8444-444444444444"
    # Note: seed only worker_conv on disk; also test store-only multi-account conv below
    _seed_transcript(brain_root, worker_conv, "Worker thread")
    store_only_conv = "55555555-5555-4555-8555-555555555555"

    base_settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_loopback_fwd",
        allowed_open_ids=["ou_owner_1", "ou_owner_2"],
    ).model_copy(
        update={
            "conversations": ConversationsConfig(
                enabled=True,
                allow_send=True,
                app_data_dirs=[str(cli_dir)],
            ),
        }
    )

    state_store.upsert_session(
        ChatSession(
            chat_id="oc_p2p_caller",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=caller_p2p_conv,
            topic_title=None,
            updated_at=iso_utc(),
        )
    )
    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_2::thread::om_worker_2",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=worker_conv,
            topic_title="worker-topic",
            topic_root_message_id="om_worker_2",
            updated_at=iso_utc(),
        )
    )
    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_2::thread::om_worker_3",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=store_only_conv,
            topic_title="alt-account-topic",
            topic_root_message_id="om_worker_3",
            updated_at=iso_utc(),
        )
    )
    p2p_turn = state_store.create_active_turn(
        chat_id="oc_p2p_caller",
        requester_open_id="ou_owner_2",
        workspace_name="demo",
        doc_alias="diary",
    )

    async def _handler(**kwargs: Any) -> AgyTurnResult:
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or worker_conv,
            status="SUCCESS",
            response="Handled over loopback bridge",
            duration_seconds=0.2,
        )

    runner = _ScriptedRunner(_handler)

    # Part A: Live daemon running -> standalone stdio MCP (`orchestrator=None`) forwards via HTTP
    with _running_bridge(base_settings, fake_feishu_client, runner, state_store) as (
        _orch,
        _orch_loop,
        srv,
    ):
        stdio_settings = base_settings.model_copy(
            update={"mcp": base_settings.mcp.model_copy(update={"port": srv.bound_port})}
        )
        conv_svc = LocalConversationsService(stdio_settings, agy_runner=runner)
        monkeypatch.setattr(conv_svc, "_query_cli_conversations", lambda: [])
        monkeypatch.setattr(conv_svc, "_discover_tmux_panes", lambda: [])

        stdio_server = create_mcp_server(
            stdio_settings,
            docs_service=_DummyDocsService(),
            store=state_store,
            conversations_service=conv_svc,
            orchestrator=None,
        )
        async with Client(stdio_server) as client:
            # Caller is P2P Feishu session without topic_title -> `🤖 来自本地会话 <8-char>`
            res_p2p = await client.call_tool(
                "send_to_local_conversation",
                {
                    "conversation_id": worker_conv[:8],
                    "message": "Ping from P2P via stdio loopback",
                    "turn_token": p2p_turn.turn_token,
                },
            )
            assert not res_p2p.is_error
            d_p2p = _extract_mcp_json(res_p2p)
            assert d_p2p["delivery"] == "feishu_bridge"
            assert d_p2p["source_label"] == f"🤖 来自本地会话 {caller_p2p_conv[:8]}"
            assert d_p2p["target_chat_id"] == "oc_grp_2::thread::om_worker_2"

            # Caller has NO turn_token (local tmux agy) AND targets store-only conv prefix
            res_local = await client.call_tool(
                "send_to_local_conversation",
                {
                    "conversation_id": store_only_conv[:8],
                    "message": "Ping from standalone tmux without turn_token",
                },
            )
            assert not res_local.is_error
            d_local = _extract_mcp_json(res_local)
            assert d_local["delivery"] == "feishu_bridge"
            assert d_local["conversation_id"] == store_only_conv
            assert d_local["source_label"] == "🤖 来自本地会话"
            assert d_local["target_chat_id"] == "oc_grp_2::thread::om_worker_3"
            assert d_local["topic_title"] == "alt-account-topic"

            _wait_until(lambda: len(runner.calls) == 2)

        assert any(
            m["reply_to_message_id"] == "om_worker_2"
            and _card_title(m) == f"🤖 来自本地会话 {caller_p2p_conv[:8]}"
            for m in fake_feishu_client.sent_messages
        )
        assert any(
            m["reply_to_message_id"] == "om_worker_3" and _card_title(m) == "🤖 来自本地会话"
            for m in fake_feishu_client.sent_messages
        )
        # Verify sender_open_id ("ou_owner_2") propagated cleanly over loopback HTTP to orchestrator
        worker2_audits = state_store.list_recent_audit_logs(
            limit=5, chat_id="oc_grp_2::thread::om_worker_2"
        )
        assert any(
            a.action == "local_bridge_send"
            and a.actor_open_id == "ou_owner_2"
            and a.detail.get("source_label") == f"🤖 来自本地会话 {caller_p2p_conv[:8]}"
            for a in worker2_audits
        )

        # Also validate bad source_label / sender_open_id types on HTTP endpoint return 400
        headers = _auth_headers("sec_loopback_fwd")
        r_bad_label = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_1", "text": "hi", "source_label": 123},
            headers=headers,
            timeout=3.0,
        )
        assert r_bad_label.status_code == 400
        r_bad_sender = httpx.post(
            f"{srv.base_url}/api/local/sessions/send",
            json={"chat_id": "oc_1", "text": "hi", "sender_open_id": ["ou_1"]},
            headers=headers,
            timeout=3.0,
        )
        assert r_bad_sender.status_code == 400

    # Part B: Daemon is now stopped (loopback port unreachable) -> graceful fallback to async Popen
    closed_port = srv.bound_port
    offline_settings = base_settings.model_copy(
        update={"mcp": base_settings.mcp.model_copy(update={"port": closed_port})}
    )
    offline_conv_svc = LocalConversationsService(offline_settings, agy_runner=runner)
    monkeypatch.setattr(offline_conv_svc, "_query_cli_conversations", lambda: [])
    monkeypatch.setattr(offline_conv_svc, "_discover_tmux_panes", lambda: [])

    popen_calls: list[list[str]] = []

    class _FakePopen:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            self.pid = 777001
            popen_calls.append(cmd)

    monkeypatch.setattr(conv_mod.subprocess, "Popen", _FakePopen)

    offline_server = create_mcp_server(
        offline_settings,
        docs_service=_DummyDocsService(),
        store=state_store,
        conversations_service=offline_conv_svc,
        orchestrator=None,
    )
    async with Client(offline_server) as client:
        res_fb = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv,
                "message": "Fallback when daemon offline",
            },
        )
        assert not res_fb.is_error
        d_fb = _extract_mcp_json(res_fb)
        assert d_fb["delivery"] == "async"
        assert d_fb["status"] == "dispatched_async"
        assert d_fb["pid"] == 777001
        assert len(popen_calls) == 1
        assert worker_conv in popen_calls[0]


async def test_send_to_local_conversation_guards_and_preserved_modes(
    test_settings: Settings,
    fake_feishu_client: Any,
    state_store: StateStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from feishu_agent.agy import conversations as conv_mod

    cli_dir = tmp_path / "agy-cli"
    brain_root = cli_dir / "brain"
    brain_root.mkdir(parents=True)

    master_conv = "66666666-6666-4666-8666-666666666666"
    worker_conv = "77777777-7777-4777-8777-777777777777"
    _seed_transcript(brain_root, master_conv, "Master")
    _seed_transcript(brain_root, worker_conv, "Worker")

    settings = _with_secret_and_feishu(
        test_settings,
        app_secret="sec_guards",
        allowed_open_ids=["ou_owner_1"],
    ).model_copy(
        update={
            "conversations": ConversationsConfig(
                enabled=True,
                allow_send=True,
                app_data_dirs=[str(cli_dir)],
            ),
        }
    )

    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_g::thread::om_master_g",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=master_conv,
            topic_title="master-topic",
            topic_root_message_id="om_master_g",
            updated_at=iso_utc(),
        )
    )
    state_store.upsert_session(
        ChatSession(
            chat_id="oc_grp_g::thread::om_worker_g",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id=worker_conv,
            topic_title="worker-topic",
            topic_root_message_id="om_worker_g",
            updated_at=iso_utc(),
        )
    )
    master_turn = state_store.create_active_turn(
        chat_id="oc_grp_g::thread::om_master_g",
        requester_open_id="ou_owner_1",
        workspace_name="demo",
        doc_alias="diary",
    )

    orch_submissions: list[dict[str, Any]] = []

    class _SpyOrch:
        async def submit_local_message(self, **kwargs: Any) -> dict[str, Any]:
            orch_submissions.append(kwargs)
            return {
                "ok": True,
                "chat_id": kwargs["chat_id"],
                "delivery": "feishu_bridge",
                "queued": False,
                "queue_length": 0,
                "steered": False,
                "item_id": None,
            }

    async def _sync_handler(**kwargs: Any) -> AgyTurnResult:
        return AgyTurnResult(
            conversation_id=kwargs["conversation_id"] or worker_conv,
            status="SUCCESS",
            response="sync-direct-reply",
            duration_seconds=0.1,
        )

    runner = _ScriptedRunner(_sync_handler)
    conv_svc = LocalConversationsService(settings, agy_runner=runner)
    monkeypatch.setattr(conv_svc, "_query_cli_conversations", lambda: [])
    monkeypatch.setattr(conv_svc, "_discover_tmux_panes", lambda: [])

    spy_orch = _SpyOrch()
    server = create_mcp_server(
        settings,
        docs_service=_DummyDocsService(),
        store=state_store,
        conversations_service=conv_svc,
        orchestrator=spy_orch,
    )

    async with Client(server) as client:
        # 1. Recursive self-send by conversation_id refused
        res_self_conv = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": master_conv[:8],
                "message": "loop to self by conv",
                "turn_token": master_turn.turn_token,
            },
        )
        assert res_self_conv.is_error
        assert "recursive" in res_self_conv.content[0].text.lower()

        # 2. Recursive self-send by chat_id refused even if caller_session has no agy_conversation_id
        orig_get_session = state_store.get_session
        monkeypatch.setattr(
            state_store,
            "get_session",
            lambda cid: (
                orig_get_session(cid).model_copy(update={"agy_conversation_id": None})
                if cid == "oc_grp_g::thread::om_master_g" and orig_get_session(cid) is not None
                else orig_get_session(cid)
            ),
        )
        res_self_chat = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": master_conv,
                "message": "loop to self by chat_id",
                "turn_token": master_turn.turn_token,
            },
        )
        assert res_self_chat.is_error
        assert "recursive" in res_self_chat.content[0].text.lower()
        monkeypatch.setattr(state_store, "get_session", orig_get_session)

        # 3. Explicit wait=True and delivery="sync" bypass Feishu bridge and run sync runner directly
        res_wait = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv[:8],
                "message": "quick sync check",
                "turn_token": master_turn.turn_token,
                "wait": True,
            },
        )
        assert not res_wait.is_error
        d_wait = _extract_mcp_json(res_wait)
        assert d_wait["delivery"] == "sync"
        assert d_wait["waited"] is True
        assert d_wait["response"] == "sync-direct-reply"

        res_sync = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv[:8],
                "message": "explicit sync check",
                "turn_token": master_turn.turn_token,
                "delivery": "sync",
            },
        )
        assert not res_sync.is_error
        assert _extract_mcp_json(res_sync)["delivery"] == "sync"

        # 4. Explicit delivery="tmux" without live pane fails cleanly (does NOT hijack to bridge)
        res_tmux_missing = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv[:8],
                "message": "require tmux",
                "turn_token": master_turn.turn_token,
                "delivery": "tmux",
            },
        )
        assert res_tmux_missing.is_error
        assert "tmux" in res_tmux_missing.content[0].text.lower()

        # 5. Live tmux pane takes priority over Feishu bridge when delivery="auto"
        live_pane = TmuxAgyPane(
            pane_target="dev:2.1",
            pane_id="%21",
            pane_pid=12345,
            command="agy",
            cwd=str(tmp_path),
            title=f"agy --conversation={worker_conv}",
            conversation_id=worker_conv,
        )
        monkeypatch.setattr(conv_svc, "_discover_tmux_panes", lambda: [live_pane])
        monkeypatch.setattr(
            conv_mod.shutil, "which", lambda name: "/usr/bin/tmux" if name == "tmux" else None
        )
        monkeypatch.setattr(
            conv_mod.subprocess,
            "run",
            lambda cmd, **__: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        )
        res_tmux_auto = await client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv[:8],
                "message": "deliver to live tmux",
                "turn_token": master_turn.turn_token,
                "delivery": "auto",
            },
        )
        assert not res_tmux_auto.is_error
        d_tmux = _extract_mcp_json(res_tmux_auto)
        assert d_tmux["delivery"] == "tmux"
        assert d_tmux["tmux_pane"] == "dev:2.1"

    assert orch_submissions == []

    # 6. conversations.allow_send=False is ALWAYS respected before touching Feishu bridge
    locked_settings = settings.model_copy(
        update={"conversations": settings.conversations.model_copy(update={"allow_send": False})}
    )
    locked_conv_svc = LocalConversationsService(locked_settings, agy_runner=runner)
    monkeypatch.setattr(locked_conv_svc, "_query_cli_conversations", lambda: [])
    monkeypatch.setattr(locked_conv_svc, "_discover_tmux_panes", lambda: [])
    locked_server = create_mcp_server(
        locked_settings,
        docs_service=_DummyDocsService(),
        store=state_store,
        conversations_service=locked_conv_svc,
        orchestrator=spy_orch,
    )
    async with Client(locked_server) as locked_client:
        res_locked = await locked_client.call_tool(
            "send_to_local_conversation",
            {
                "conversation_id": worker_conv,
                "message": "should be refused",
                "turn_token": master_turn.turn_token,
            },
        )
        assert res_locked.is_error
        assert "allow_send=false" in res_locked.content[0].text.lower()
    assert orch_submissions == []

