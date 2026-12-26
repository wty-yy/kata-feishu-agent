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

from feishu_agent.bridge.orchestrator import BridgeOrchestrator, _ActiveSwarmSession
from feishu_agent.config import SecretsConfig, Settings
from feishu_agent.exceptions import AgyCancelledError, FeishuAPIError
from feishu_agent.feishu.cards import (
    MAX_CARD_TABLES,
    MAX_WEB_PROMPT_CARD_CHARS,
    build_web_prompt_card,
    count_card_tables,
)
from feishu_agent.mcp_server import (
    EmbeddedMcpHttpServer,
    compute_local_bridge_token,
    create_mcp_http_app,
)
from feishu_agent.models import AgyStreamEvent, AgyTurnResult, IncomingMessage
from feishu_agent.storage.store import StateStore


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
    ) -> AgyTurnResult:
        call = {
            "prompt": prompt,
            "workspace_path": workspace_path,
            "conversation_id": conversation_id,
            "model": model,
            "on_event": on_event,
            "cancel_event": cancel_event,
            "allow_slash_commands": allow_slash_commands,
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
) -> Iterator[tuple[BridgeOrchestrator, asyncio.AbstractEventLoop, EmbeddedMcpHttpServer]]:
    """Spin up `BridgeOrchestrator` on its own thread + `EmbeddedMcpHttpServer` on ephemeral loopback port."""
    orch = BridgeOrchestrator(
        settings=settings,
        client=client,
        docs_service=_DummyDocsService(),
        agy_runner=runner,
        store=store,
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

