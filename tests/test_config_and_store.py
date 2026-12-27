"""Unit tests for configuration loading/validation and SQLite StateStore."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from feishu_agent.config import (
    DocsConfig,
    FeishuConfig,
    SecretsConfig,
    WorkspacesConfig,
    load_settings,
)
from feishu_agent.exceptions import AuthorizationError, ConfigError
from feishu_agent.models import ChatSession
from feishu_agent.storage.store import StateStore, iso_utc, utc_now


class TestConfigLoading:
    def test_load_settings_valid_yaml_and_env_precedence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws_dir = tmp_path / "ws_alpha"
        ws_dir.mkdir()
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            """
app:
  db_path: "./data/app.db"
  media_dir: "./data/media"
  max_concurrency: 4
feishu:
  domain: "feishu"
  allowed_open_ids: ["ou_123"]
  allow_group_at: true
  allowed_chat_ids: ["oc_grp_1"]
workspaces:
  items:
    alpha:
      path: "./ws_alpha"
      description: "Alpha workspace"
docs:
  items:
    diary:
      target: "https://example.feishu.cn/docx/doxcn123"
      description: "Diary"
""",
            encoding="utf-8",
        )
        env_file = tmp_path / ".env"
        env_file.write_text(
            "FEISHU_APP_ID=cli_from_dotenv\nFEISHU_APP_SECRET=sec_from_dotenv\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("FEISHU_APP_ID", raising=False)
        monkeypatch.setenv("FEISHU_APP_SECRET", "sec_from_process_env")

        settings = load_settings(cfg)
        assert settings.workspaces.default == "alpha"
        assert settings.docs.default == "diary"
        assert settings.resolved_db_path == (tmp_path / "data" / "app.db").resolve()
        assert settings.resolved_media_dir == (tmp_path / "data" / "media").resolve()
        assert settings.resolve_workspace_path("alpha") == ws_dir.resolve()
        assert settings.secrets.app_id == "cli_from_dotenv"
        # Process env overrides .env file
        assert settings.secrets.app_secret == "sec_from_process_env"
        assert settings.secrets.is_configured is True

    def test_missing_and_invalid_config_raise_config_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_settings(tmp_path / "missing.yaml")

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("app: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="parse YAML"):
            load_settings(bad_yaml)

        non_mapping = tmp_path / "list.yaml"
        non_mapping.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="YAML mapping"):
            load_settings(non_mapping)

    def test_invalid_defaults_fail_validation(self) -> None:
        with pytest.raises(ValueError, match="workspaces.default"):
            WorkspacesConfig(
                default="nonexistent",
                items={"real": {"path": "/tmp"}},  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="docs.default"):
            DocsConfig(
                default="missing",
                items={"diary": {"target": "doxcn1"}},  # type: ignore[arg-type]
            )

    def test_workspace_whitelist_and_sender_chat_auth(self, test_settings) -> None:
        with pytest.raises(AuthorizationError):
            test_settings.resolve_workspace_path("unlisted_ws")

        assert test_settings.is_sender_allowed("ou_owner_1") is True
        assert test_settings.is_sender_allowed("ou_stranger") is False
        assert test_settings.is_sender_allowed("") is False

        # Group allowed when allow_group_at=True and allowed_chat_ids is empty
        assert test_settings.is_chat_allowed("oc_any", "group") is True
        assert test_settings.is_chat_allowed("oc_any", "p2p") is True

        # Restrict group chats
        restricted = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_owner_1"],
                    allow_group_at=True,
                    allowed_chat_ids=["oc_allowed_group"],
                )
            }
        )
        assert restricted.is_chat_allowed("oc_allowed_group", "group") is True
        assert restricted.is_chat_allowed("oc_other_group", "group") is False
        assert restricted.is_chat_allowed("oc_dm", "p2p") is True

        # Disable group entirely
        no_groups = test_settings.model_copy(
            update={"feishu": FeishuConfig(allowed_open_ids=["ou_owner_1"], allow_group_at=False)}
        )
        assert no_groups.is_chat_allowed("oc_any", "group") is False

    def test_secrets_placeholder_rejected(self, test_settings) -> None:
        placeholder = test_settings.model_copy(
            update={"secrets": SecretsConfig(app_id="cli_xxxxxxxxxxxxxxxx", app_secret="xxxxxxxx")}
        )
        assert placeholder.secrets.is_configured is False
        with pytest.raises(ConfigError):
            placeholder.require_feishu_secrets()


class TestStateStore:
    def test_event_dedup_and_pruning(self, state_store: StateStore) -> None:
        assert state_store.record_event_if_new("evt_1", "om_1") is True
        assert state_store.record_event_if_new("evt_1", "om_1") is False
        assert state_store.record_event_if_new("evt_2", "om_2") is True

        # Backdate evt_1 to test pruning
        old_ts = iso_utc(utc_now() - timedelta(days=10))
        with state_store._lock:
            state_store._conn.execute(
                "UPDATE processed_events SET received_at = ? WHERE event_id = ?",
                (old_ts, "evt_1"),
            )
        removed = state_store.prune_old_events(max_age_days=7)
        assert removed == 1
        assert state_store.record_event_if_new("evt_1", "om_1") is True

    def test_chat_sessions_crud(self, state_store: StateStore) -> None:
        assert state_store.get_session("oc_1") is None

        session = ChatSession(
            chat_id="oc_1",
            workspace_name="demo",
            doc_alias="diary",
            agy_conversation_id="conv_abc",
            model_override="gemini-test",
            updated_at=iso_utc(),
        )
        saved = state_store.upsert_session(session)
        assert saved.chat_id == "oc_1"

        loaded = state_store.get_session("oc_1")
        assert loaded is not None
        assert loaded.agy_conversation_id == "conv_abc"
        assert loaded.model_override == "gemini-test"

        state_store.clear_session_conversation("oc_1")
        cleared = state_store.get_session("oc_1")
        assert cleared is not None
        assert cleared.agy_conversation_id is None
        assert cleared.workspace_name == "demo"

    def test_find_session_by_conversation_id_exact_case_recency_and_prefix(
        self, state_store: StateStore
    ) -> None:
        conv_a = "11111111-aaaa-4bbb-8ccc-000000000001"
        conv_b = "11111111-dddd-4eee-8fff-000000000002"
        conv_unique = "abcdef12-3456-4789-8abc-def012345678"

        assert state_store.find_session_by_conversation_id("") is None
        assert state_store.find_session_by_conversation_id(conv_a) is None

        # Two rows sharing conv_a with different updated_at timestamps
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_grp::thread::om_old",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_a,
                topic_title="older-topic",
                updated_at=iso_utc(),
            )
        )
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_grp::thread::om_new",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_a,
                topic_title="newer-topic",
                updated_at=iso_utc(),
            )
        )
        # Force deterministic timestamp ordering
        old_ts = iso_utc(utc_now() - timedelta(minutes=10))
        new_ts = iso_utc(utc_now() + timedelta(minutes=1))
        with state_store._lock:
            state_store._conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE chat_id = ?",
                (old_ts, "oc_grp::thread::om_old"),
            )
            state_store._conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE chat_id = ?",
                (new_ts, "oc_grp::thread::om_new"),
            )

        # Case-insensitive exact match picks the most recent updated_at row
        found = state_store.find_session_by_conversation_id(conv_a.upper())
        assert found is not None
        assert found.chat_id == "oc_grp::thread::om_new"
        assert found.topic_title == "newer-topic"

        # Add conv_b sharing the first 8 chars with conv_a, plus a unique conv_unique
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_grp::thread::om_other",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_b,
                topic_title="other-topic",
                updated_at=iso_utc(),
            )
        )
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_grp::thread::om_unique",
                workspace_name="demo",
                doc_alias="diary",
                agy_conversation_id=conv_unique,
                topic_title="worker-topic",
                updated_at=iso_utc(),
            )
        )

        # Exact-only default does not match short prefix
        assert state_store.find_session_by_conversation_id("abcdef12") is None

        # Unambiguous prefix succeeds when allow_prefix=True
        pref_found = state_store.find_session_by_conversation_id("ABCDEF12", allow_prefix=True)
        assert pref_found is not None
        assert pref_found.chat_id == "oc_grp::thread::om_unique"

        # Ambiguous prefix (matches both conv_a and conv_b) returns None
        assert state_store.find_session_by_conversation_id("11111111", allow_prefix=True) is None

        # Too-short prefix or LIKE wildcard injection returns None
        assert state_store.find_session_by_conversation_id("abcde", allow_prefix=True) is None
        assert state_store.find_session_by_conversation_id("abcdef%", allow_prefix=True) is None
        assert state_store.find_session_by_conversation_id("abcdef__", allow_prefix=True) is None

    def test_active_turn_lifecycle_and_expiry(self, state_store: StateStore) -> None:
        turn = state_store.create_active_turn(
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
            ttl_seconds=60,
        )
        fetched = state_store.get_active_turn(turn.turn_token)
        assert fetched is not None
        assert fetched.requester_open_id == "ou_owner_1"

        # Force expiry
        expired_turn = state_store.create_active_turn(
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
            ttl_seconds=-5,
        )
        assert state_store.get_active_turn(expired_turn.turn_token) is None

        state_store.delete_active_turn(turn.turn_token)
        assert state_store.get_active_turn(turn.turn_token) is None

    def test_pending_approvals_cas_and_expiry(self, state_store: StateStore) -> None:
        apr = state_store.create_pending_approval(
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            action_type="replace_block",
            document_id="doxcnDiary123",
            doc_label="2026 日记",
            summary="Replace paragraph",
            preview_before="Old text",
            preview_after="New text",
            payload={"block_id": "blk_p1", "elements": []},
            ttl_minutes=30,
        )
        assert len(state_store.list_pending_approvals("oc_1", only_unnotified=True)) == 1

        state_store.mark_approval_card_sent(apr.approval_id, "om_card_10")
        assert len(state_store.list_pending_approvals("oc_1", only_unnotified=True)) == 0
        assert len(state_store.list_pending_approvals("oc_1", only_unnotified=False)) == 1

        # Atomic CAS: first wins, second fails
        assert (
            state_store.transition_approval(
                apr.approval_id,
                expected_status="pending",
                new_status="approved",
                result_message="Executing",
            )
            is True
        )
        assert (
            state_store.transition_approval(
                apr.approval_id,
                expected_status="pending",
                new_status="approved",
                result_message="Duplicate",
            )
            is False
        )
        assert (
            state_store.transition_approval(
                apr.approval_id,
                expected_status="approved",
                new_status="executed",
                result_message="Done",
            )
            is True
        )
        final = state_store.get_pending_approval(apr.approval_id)
        assert final is not None
        assert final.status == "executed"
        assert final.result_message == "Done"

        # Stale approval expiration
        stale = state_store.create_pending_approval(
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            action_type="delete_blocks",
            document_id="doxcnDiary123",
            doc_label="2026 日记",
            summary="Delete old line",
            preview_before="Old",
            preview_after="",
            payload={"block_ids": ["blk_p1"]},
            ttl_minutes=-1,
        )
        expired_count = state_store.expire_stale_approvals()
        assert expired_count == 1
        stale_reloaded = state_store.get_pending_approval(stale.approval_id)
        assert stale_reloaded is not None
        assert stale_reloaded.status == "expired"

    def test_audit_logs(self, state_store: StateStore) -> None:
        id1 = state_store.append_audit_log(
            actor_open_id="ou_owner_1",
            chat_id="oc_1",
            action="append_markdown",
            target="doxcnDiary123",
            status="ok",
            detail={"blocks": 2},
        )
        id2 = state_store.append_audit_log(
            actor_open_id="ou_owner_1",
            chat_id="oc_2",
            action="approval_cancel",
            target="doxcnWeekly789",
            status="cancelled",
            detail={"approval_id": "apr_xyz"},
        )
        assert id2 > id1

        all_logs = state_store.list_recent_audit_logs(limit=10)
        assert [entry.action for entry in all_logs] == ["approval_cancel", "append_markdown"]
        assert all_logs[0].detail["approval_id"] == "apr_xyz"

        filtered = state_store.list_recent_audit_logs(limit=10, chat_id="oc_1")
        assert len(filtered) == 1
        assert filtered[0].target == "doxcnDiary123"
