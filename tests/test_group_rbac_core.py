"""Unit tests for Group Full-Context & Per-Member RBAC core schema, store, client, and mentions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from feishu_agent.config import (
    CAPABILITY_FIELDS,
    ROLE_PRESETS,
    EffectivePermissions,
    FeishuConfig,
    GroupPolicyConfig,
    MemberConfig,
    MemberPermissionOverrides,
    Settings,
    build_effective_permissions,
    load_settings,
)
from feishu_agent.feishu import (
    LarkFeishuClient,
    is_bot_mentioned,
    parse_im_message_event,
    render_mentions_as_names,
    strip_bot_mentions,
)
from feishu_agent.models import ActiveTurn
from feishu_agent.storage.store import StateStore


class TestRbacModelsAndPresets:
    def test_role_presets_capabilities(self) -> None:
        # admin: all True
        admin_caps = ROLE_PRESETS["admin"]
        assert all(getattr(admin_caps, field) is True for field in CAPABILITY_FIELDS)

        # trusted_member: local files/cmds, read docs, goals, swarm; no doc write, local conv, admin
        trusted = ROLE_PRESETS["trusted_member"]
        assert trusted.can_chat is True
        assert trusted.can_use_local_files is True
        assert trusted.can_run_commands is True
        assert trusted.can_access_feishu_docs is True
        assert trusted.can_write_feishu_docs is False
        assert trusted.can_use_local_conversations is False
        assert trusted.can_manage_goals is True
        assert trusted.can_use_swarm is True
        assert trusted.can_admin_commands is False

        # member: safe default, chat only
        member = ROLE_PRESETS["member"]
        assert member.can_chat is True
        for field in CAPABILITY_FIELDS:
            if field != "can_chat":
                assert getattr(member, field) is False

        # readonly: chat + read feishu docs only
        readonly = ROLE_PRESETS["readonly"]
        assert readonly.can_chat is True
        assert readonly.can_access_feishu_docs is True
        for field in CAPABILITY_FIELDS:
            if field not in ("can_chat", "can_access_feishu_docs"):
                assert getattr(readonly, field) is False

    def test_effective_permissions_helpers(self) -> None:
        admin_perms = build_effective_permissions("admin", display_name="Owner")
        assert admin_perms.is_admin is True
        assert admin_perms.has_any_mcp_capability is True
        assert admin_perms.can_use_workspace("any_ws", default_workspace="demo") is True

        member_perms = build_effective_permissions("member", display_name="Alice")
        assert member_perms.is_admin is False
        assert member_perms.has_any_mcp_capability is False
        assert member_perms.can_use_workspace("demo", default_workspace="demo") is True
        assert member_perms.can_use_workspace("other", default_workspace="demo") is False

        scoped_perms = build_effective_permissions(
            "trusted_member",
            allowed_workspaces=["ws_a", "ws_b"],
        )
        assert scoped_perms.has_any_mcp_capability is True
        assert scoped_perms.can_use_workspace("ws_a", default_workspace="demo") is True
        assert scoped_perms.can_use_workspace("demo", default_workspace="demo") is False

    def test_active_turn_backward_compatibility(self) -> None:
        legacy_turn = ActiveTurn(
            turn_token="turn_abc",
            chat_id="oc_1",
            requester_open_id="ou_owner_1",
            workspace_name="demo",
            doc_alias="diary",
            created_at="2026-01-01T00:00:00+00:00",
            expires_at="2026-01-01T00:15:00+00:00",
        )
        assert legacy_turn.role == "admin"
        assert legacy_turn.permissions is None

        member_perms = build_effective_permissions("member", display_name="Alice")
        rbac_turn = ActiveTurn(
            turn_token="turn_def",
            chat_id="oc_grp_1",
            requester_open_id="ou_alice",
            workspace_name="demo",
            doc_alias="diary",
            role="member",
            permissions=member_perms,
            created_at="2026-01-01T00:00:00+00:00",
            expires_at="2026-01-01T00:15:00+00:00",
        )
        assert rbac_turn.role == "member"
        assert rbac_turn.permissions is not None
        assert rbac_turn.permissions.can_use_local_files is False

    def test_yaml_loading_with_and_without_rbac_sections(self, tmp_path: Path) -> None:
        ws_dir = tmp_path / "ws"
        ws_dir.mkdir()

        # Legacy config without feishu.members / feishu.groups
        legacy_cfg = tmp_path / "legacy.yaml"
        legacy_cfg.write_text(
            """
feishu:
  allowed_open_ids: ["ou_admin_1"]
  allow_group_at: true
  allowed_chat_ids: ["oc_legacy_1"]
workspaces:
  items:
    demo:
      path: "./ws"
""",
            encoding="utf-8",
        )
        legacy_settings = load_settings(legacy_cfg)
        assert legacy_settings.feishu.members == {}
        assert legacy_settings.feishu.groups == {}
        assert legacy_settings.is_global_admin("ou_admin_1") is True
        assert legacy_settings.is_global_admin("ou_guest") is False
        assert legacy_settings.get_group_policy("oc_legacy_1") is None
        assert legacy_settings.is_chat_allowed("oc_legacy_1", "group") is True
        assert legacy_settings.is_chat_allowed("oc_other", "group") is False
        assert legacy_settings.resolve_member_permissions("ou_admin_1", chat_type="p2p") is not None
        assert legacy_settings.resolve_member_permissions("ou_guest", chat_type="p2p") is None
        assert (
            legacy_settings.resolve_member_permissions(
                "ou_guest", chat_id="oc_legacy_1", chat_type="group"
            )
            is None
        )

        # Full RBAC config
        rbac_cfg = tmp_path / "rbac.yaml"
        rbac_cfg.write_text(
            """
feishu:
  allowed_open_ids: ["ou_admin_1"]
  allowed_chat_ids: ["oc_legacy_1"]
  members:
    ou_global_reader:
      role: readonly
      display_name: "Global Reader"
  groups:
    "*":
      context_max_messages: 40
      context_max_chars: 10000
    oc_team_1:
      name: "Core Team"
      allow_all_members: true
      default_member_role: member
      default_member_overrides:
        can_access_feishu_docs: true
      session_scope: chat
      workspace: demo
      require_mention: true
      admins: ["ou_team_lead"]
      blocked_open_ids: ["ou_banned"]
      members:
        ou_alice:
          role: trusted_member
          display_name: "Alice"
          can_write_feishu_docs: true
          allowed_workspaces: ["demo"]
workspaces:
  items:
    demo:
      path: "./ws"
""",
            encoding="utf-8",
        )
        rbac_settings = load_settings(rbac_cfg)
        policy = rbac_settings.get_group_policy("oc_team_1")
        assert policy is not None
        assert policy.name == "Core Team"
        assert policy.context_max_messages == 40  # inherited from "*"
        assert policy.session_scope == "chat"
        assert policy.default_member_overrides.can_access_feishu_docs is True
        assert rbac_settings.is_chat_allowed("oc_team_1", "group") is True
        assert rbac_settings.is_chat_allowed("oc_legacy_1", "group") is True
        assert rbac_settings.is_chat_allowed("oc_unknown", "group") is False


class TestPermissionResolutionAndPolicies:
    def _make_settings(self, test_settings: Settings, feishu_cfg: FeishuConfig) -> Settings:
        return test_settings.model_copy(update={"feishu": feishu_cfg})

    def test_full_precedence_chain(self, test_settings: Settings) -> None:
        settings = self._make_settings(
            test_settings,
            FeishuConfig(
                allowed_open_ids=["ou_global_admin"],
                allowed_chat_ids=["oc_legacy"],
                members={
                    "ou_global_mem": MemberConfig(
                        role="readonly",
                        display_name="Global Member",
                    ),
                    "ou_layered": MemberConfig(
                        role="trusted_member",
                        display_name="Layered User",
                        can_write_feishu_docs=True,
                        allowed_workspaces=["ws_global"],
                    ),
                },
                groups={
                    "oc_team": GroupPolicyConfig(
                        name="Team Chat",
                        allow_all_members=True,
                        default_member_role="member",
                        default_member_overrides=MemberPermissionOverrides(
                            can_access_feishu_docs=True
                        ),
                        admins=["ou_grp_admin"],
                        blocked_open_ids=["ou_blocked_user"],
                        members={
                            "ou_layered": MemberConfig(
                                role="readonly",
                                can_use_local_files=True,
                            ),
                            "ou_yaml_mem": MemberConfig(
                                role="trusted_member",
                                display_name="YAML Member",
                                can_write_feishu_docs=True,
                            ),
                        },
                    ),
                    "oc_closed": GroupPolicyConfig(
                        allow_all_members=False,
                    ),
                    "oc_disabled": GroupPolicyConfig(
                        enabled=False,
                        allow_all_members=True,
                    ),
                },
            ),
        )

        # 1. Global admin -> always admin unless explicitly blocked
        p_admin = settings.resolve_member_permissions(
            "ou_global_admin", chat_id="oc_team", chat_type="group"
        )
        assert p_admin is not None
        assert p_admin.role == "admin"
        assert p_admin.can_admin_commands is True

        # Explicitly blocking even a global admin in a specific group returns None
        p_blocked_admin = settings.resolve_member_permissions(
            "ou_global_admin",
            chat_id="oc_team",
            chat_type="group",
            runtime_group_override={"blocked_add": ["ou_global_admin"]},
        )
        assert p_blocked_admin is None
        # Still admin in P2P and other groups
        assert (
            settings.resolve_member_permissions("ou_global_admin", chat_type="p2p") is not None
        )

        # 2. Group blocked_open_ids -> None
        assert (
            settings.resolve_member_permissions(
                "ou_blocked_user", chat_id="oc_team", chat_type="group"
            )
            is None
        )

        # Unblocking via runtime override restores access via allow_all_members
        p_unblocked = settings.resolve_member_permissions(
            "ou_blocked_user",
            chat_id="oc_team",
            chat_type="group",
            runtime_group_override={"blocked_remove": ["ou_blocked_user"]},
        )
        assert p_unblocked is not None
        assert p_unblocked.role == "member"
        assert p_unblocked.can_access_feishu_docs is True  # from default_member_overrides

        # 3. Group admins -> admin only in that group
        p_grp_admin = settings.resolve_member_permissions(
            "ou_grp_admin", chat_id="oc_team", chat_type="group"
        )
        assert p_grp_admin is not None
        assert p_grp_admin.role == "admin"
        assert p_grp_admin.can_admin_commands is True
        assert (
            settings.resolve_member_permissions(
                "ou_grp_admin", chat_id="oc_closed", chat_type="group"
            )
            is None
        )
        assert settings.resolve_member_permissions("ou_grp_admin", chat_type="p2p") is None

        # 4. Runtime override > YAML group member > YAML global member > allow_all_members
        # Partial runtime capability toggle preserves underlying role & display_name
        p_rt_partial = settings.resolve_member_permissions(
            "ou_yaml_mem",
            chat_id="oc_team",
            chat_type="group",
            runtime_group_override={
                "members": {"ou_yaml_mem": {"can_use_local_conversations": True}}
            },
        )
        assert p_rt_partial is not None
        assert p_rt_partial.role == "trusted_member"
        assert p_rt_partial.display_name == "YAML Member"
        assert p_rt_partial.can_write_feishu_docs is True
        assert p_rt_partial.can_use_local_conversations is True

        # Explicit runtime role downgrade resets stale lower-layer grants (no privilege leakage!)
        p_rt_downgrade = settings.resolve_member_permissions(
            "ou_yaml_mem",
            chat_id="oc_team",
            chat_type="group",
            runtime_group_override={"members": {"ou_yaml_mem": {"role": "member"}}},
        )
        assert p_rt_downgrade is not None
        assert p_rt_downgrade.role == "member"
        assert p_rt_downgrade.display_name == "YAML Member"
        assert p_rt_downgrade.can_use_local_files is False
        assert p_rt_downgrade.can_run_commands is False
        assert p_rt_downgrade.can_write_feishu_docs is False

        # Runtime explicit None clears YAML group member and falls back to allow_all_members
        p_rt_cleared = settings.resolve_member_permissions(
            "ou_yaml_mem",
            chat_id="oc_team",
            chat_type="group",
            runtime_group_override={"members": {"ou_yaml_mem": None}},
        )
        assert p_rt_cleared is not None
        assert p_rt_cleared.role == "member"
        assert p_rt_cleared.can_access_feishu_docs is True

        # 5. YAML group member overrides YAML global member (inherits display_name)
        p_layered = settings.resolve_member_permissions(
            "ou_layered", chat_id="oc_team", chat_type="group"
        )
        assert p_layered is not None
        assert p_layered.role == "readonly"
        assert p_layered.display_name == "Layered User"
        assert p_layered.can_use_local_files is True
        assert p_layered.can_write_feishu_docs is False  # did NOT leak from global member

        # 6. YAML global member overrides allow_all_members default
        p_global_mem = settings.resolve_member_permissions(
            "ou_global_mem", chat_id="oc_team", chat_type="group"
        )
        assert p_global_mem is not None
        assert p_global_mem.role == "readonly"
        assert p_global_mem.display_name == "Global Member"
        assert p_global_mem.can_access_feishu_docs is True

        # Also works in P2P for configured feishu.members
        p_global_p2p = settings.resolve_member_permissions("ou_global_mem", chat_type="p2p")
        assert p_global_p2p is not None
        assert p_global_p2p.role == "readonly"

        # 7. Unlisted member in open group gets default_member_role + default_member_overrides
        p_open_guest = settings.resolve_member_permissions(
            "ou_random_colleague", chat_id="oc_team", chat_type="group"
        )
        assert p_open_guest is not None
        assert p_open_guest.role == "member"
        assert p_open_guest.can_chat is True
        assert p_open_guest.can_access_feishu_docs is True
        assert p_open_guest.can_use_local_files is False
        assert p_open_guest.can_run_commands is False

        # 8. Unlisted member in closed group gets None
        assert (
            settings.resolve_member_permissions(
                "ou_random_colleague", chat_id="oc_closed", chat_type="group"
            )
            is None
        )

        # 9. Disabled group denies everyone and fails is_chat_allowed
        assert settings.is_chat_allowed("oc_disabled", "group") is False
        assert (
            settings.resolve_member_permissions(
                "ou_global_admin", chat_id="oc_disabled", chat_type="group"
            )
            is None
        )

    def test_runtime_policy_for_unconfigured_group_and_is_chat_allowed(
        self, test_settings: Settings
    ) -> None:
        settings = self._make_settings(
            test_settings,
            FeishuConfig(
                allowed_open_ids=["ou_admin"],
                allowed_chat_ids=["oc_only_allowed"],
                groups={
                    "*": GroupPolicyConfig(enabled=True, context_max_messages=30),
                    "oc_explicit_group": GroupPolicyConfig(enabled=True, allow_all_members=True),
                },
            ),
        )
        # Explicit group in feishu.groups is allowed even when allowed_chat_ids is non-empty
        assert settings.is_chat_allowed("oc_explicit_group", "group") is True
        assert settings.is_chat_allowed("oc_only_allowed", "group") is True
        # Wildcard "*" does NOT bypass non-empty allowed_chat_ids
        assert settings.is_chat_allowed("oc_random_group", "group") is False

        # Runtime override synthesizes policy for an unconfigured group
        plain_settings = self._make_settings(
            test_settings,
            FeishuConfig(allowed_open_ids=["ou_admin"]),
        )
        assert plain_settings.get_group_policy("oc_new") is None
        synthesized = plain_settings.get_group_policy(
            "oc_new",
            runtime_override={
                "allow_all_members": True,
                "default_member_role": "readonly",
                "session_scope": "chat",
                "require_mention": False,
                "admins_add": ["ou_new_admin"],
            },
        )
        assert synthesized is not None
        assert synthesized.allow_all_members is True
        assert synthesized.default_member_role == "readonly"
        assert synthesized.session_scope == "chat"
        assert synthesized.require_mention is False
        assert synthesized.admins == ["ou_new_admin"]

        perms = plain_settings.resolve_member_permissions(
            "ou_anyone",
            chat_id="oc_new",
            chat_type="group",
            runtime_group_override={"allow_all_members": True, "default_member_role": "readonly"},
        )
        assert perms is not None
        assert perms.role == "readonly"
        assert perms.can_access_feishu_docs is True

    def test_partial_group_member_overlay_on_global_member(self, test_settings: Settings) -> None:
        settings = self._make_settings(
            test_settings,
            FeishuConfig(
                allowed_open_ids=["ou_admin"],
                members={
                    "ou_dev": MemberConfig(
                        role="trusted_member",
                        display_name="Dev",
                    )
                },
                groups={
                    "oc_sandbox": GroupPolicyConfig(
                        members={
                            "ou_dev": MemberConfig(can_run_commands=False),
                        }
                    )
                },
            ),
        )
        perms = settings.resolve_member_permissions(
            "ou_dev", chat_id="oc_sandbox", chat_type="group"
        )
        assert perms is not None
        assert perms.role == "trusted_member"
        assert perms.display_name == "Dev"
        assert perms.can_use_local_files is True
        assert perms.can_run_commands is False


class TestStateStoreGroupContextAndRbac:
    def test_group_messages_record_dedup_prune_and_list(self, state_store: StateStore) -> None:
        # Idempotent insert
        assert (
            state_store.record_group_message(
                message_id="om_1",
                chat_id="oc_grp_1",
                sender_open_id="ou_alice",
                sender_name="Alice",
                content="first message",
                created_at_ms=1000,
                retain_limit=5,
            )
            is True
        )
        assert (
            state_store.record_group_message(
                message_id="om_1",
                chat_id="oc_grp_1",
                sender_open_id="ou_alice",
                sender_name="Alice",
                content="duplicate ignored",
                created_at_ms=1000,
                retain_limit=5,
            )
            is False
        )

        # Record messages in another chat to verify per-chat pruning isolation
        assert (
            state_store.record_group_message(
                message_id="om_other_1",
                chat_id="oc_grp_2",
                content="other chat msg",
                created_at_ms=500,
                retain_limit=5,
            )
            is True
        )

        # Insert 6 more into oc_grp_1 with retain_limit=5 -> keeps newest 5 (om_3..om_7)
        for idx in range(2, 8):
            assert (
                state_store.record_group_message(
                    message_id=f"om_{idx}",
                    chat_id="oc_grp_1",
                    thread_id="omt_a" if idx % 2 == 0 else "",
                    sender_open_id="ou_bob",
                    sender_name="Bob",
                    content=f"msg #{idx}",
                    created_at_ms=idx * 1000,
                    retain_limit=5,
                )
                is True
            )

        assert state_store.count_group_messages("oc_grp_1") == 5
        assert state_store.count_group_messages("oc_grp_2") == 1

        # Chronological oldest-first order
        all_msgs = state_store.list_group_messages("oc_grp_1", limit=10)
        assert [m.message_id for m in all_msgs] == ["om_3", "om_4", "om_5", "om_6", "om_7"]

        # Limiting returns the NEWEST `limit` messages in chronological order
        newest_two = state_store.list_group_messages("oc_grp_1", limit=2)
        assert [m.message_id for m in newest_two] == ["om_6", "om_7"]

        # Incremental after_ms + exclude_message_id
        incremental = state_store.list_group_messages(
            "oc_grp_1",
            after_ms=4000,
            exclude_message_id="om_7",
            limit=10,
        )
        assert [m.message_id for m in incremental] == ["om_5", "om_6"]

        # Thread filter
        thread_only = state_store.list_group_messages(
            "oc_grp_1",
            thread_id="omt_a",
            limit=10,
        )
        assert [m.message_id for m in thread_only] == ["om_4", "om_6"]

        main_only = state_store.list_group_messages(
            "oc_grp_1",
            thread_id="",
            limit=10,
        )
        assert [m.message_id for m in main_only] == ["om_3", "om_5", "om_7"]

        # Recent speakers helper (deduped, newest-active first, skips app/bot senders, uses name cache)
        state_store.record_group_message(
            message_id="om_bot_reply",
            chat_id="oc_grp_1",
            sender_open_id="ou_bot_1",
            sender_name="Bot",
            sender_type="app",
            content="bot reply",
            created_at_ms=9000,
            retain_limit=20,
        )
        state_store.record_group_message(
            message_id="om_carol",
            chat_id="oc_grp_1",
            sender_open_id="ou_carol",
            sender_name="",
            sender_type="user",
            content="hi",
            created_at_ms=8000,
            retain_limit=20,
        )
        state_store.set_cached_user_name("ou_carol", "Carol Lin")
        speakers = state_store.list_recent_group_speakers("oc_grp_1", limit=10)
        assert [s["open_id"] for s in speakers] == ["ou_carol", "ou_bob"]
        assert speakers[0]["display_name"] == "Carol Lin"
        assert speakers[1]["display_name"] == "Bob"

    def test_cursors_policy_overrides_and_user_name_cache(self, state_store: StateStore) -> None:
        # Cursors
        assert state_store.get_group_context_cursor("oc_grp_1") == (0, "")
        state_store.set_group_context_cursor("oc_grp_1", 1700000001000, "om_10")
        assert state_store.get_group_context_cursor("oc_grp_1") == (1700000001000, "om_10")
        state_store.set_group_context_cursor("oc_grp_1", 1700000005000, "om_15")
        assert state_store.get_group_context_cursor("oc_grp_1") == (1700000005000, "om_15")
        assert state_store.get_group_context_cursor("oc_grp_1::thread::om_1") == (0, "")

        # Group policy overrides backed by runtime_settings key `group_policy:{chat_id}`
        assert state_store.get_group_policy_override("oc_grp_1") == {}
        override = {
            "allow_all_members": True,
            "members": {"ou_alice": {"role": "trusted_member", "can_access_feishu_docs": True}},
        }
        state_store.set_group_policy_override("oc_grp_1", override)
        assert state_store.get_group_policy_override("oc_grp_1") == override
        raw_setting = state_store.get_runtime_setting("group_policy:oc_grp_1")
        assert raw_setting is not None
        assert json.loads(raw_setting) == override

        # Empty override deletes the key
        state_store.set_group_policy_override("oc_grp_1", {})
        assert state_store.get_group_policy_override("oc_grp_1") == {}
        assert state_store.get_runtime_setting("group_policy:oc_grp_1") is None

        # User display name cache
        assert state_store.get_cached_user_name("ou_alice") is None
        state_store.set_cached_user_name("ou_alice", "Alice Wang")
        assert state_store.get_cached_user_name("ou_alice") == "Alice Wang"
        state_store.set_cached_user_name("ou_alice", "Alice W.")
        assert state_store.get_cached_user_name("ou_alice") == "Alice W."
        state_store.set_cached_user_name("ou_alice", "")
        assert state_store.get_cached_user_name("ou_alice") is None

    def test_active_turn_rbac_persistence_and_legacy_db_migration(self, tmp_path: Path) -> None:
        db_path = tmp_path / "legacy.db"
        # Seed a legacy database whose active_turns lacks `role` and `permissions_json`
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE active_turns (
                turn_token TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                requester_open_id TEXT NOT NULL,
                workspace_name TEXT NOT NULL,
                doc_alias TEXT NOT NULL,
                reply_to_message_id TEXT,
                reply_in_thread INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            INSERT INTO active_turns VALUES (
                'turn_legacy', 'oc_1', 'ou_owner', 'demo', 'diary',
                NULL, 0, '2026-01-01T00:00:00+00:00', '2099-01-01T00:00:00+00:00'
            );
            """
        )
        conn.close()

        store = StateStore(db_path)
        try:
            legacy = store.get_active_turn("turn_legacy")
            assert legacy is not None
            assert legacy.role == "admin"
            assert legacy.permissions is None

            perms = build_effective_permissions(
                "readonly",
                display_name="Bob",
                allowed_workspaces=["demo"],
            )
            created = store.create_active_turn(
                chat_id="oc_grp_1",
                requester_open_id="ou_bob",
                workspace_name="demo",
                doc_alias="diary",
                permissions=perms,
                ttl_seconds=300,
            )
            assert created.role == "readonly"
            assert created.permissions == perms
        finally:
            store.close()

        # Reopen to verify persistence across processes
        store2 = StateStore(db_path)
        try:
            loaded = store2.get_active_turn(created.turn_token)
            assert loaded is not None
            assert loaded.role == "readonly"
            assert loaded.permissions is not None
            assert isinstance(loaded.permissions, EffectivePermissions)
            assert loaded.permissions.can_access_feishu_docs is True
            assert loaded.permissions.can_write_feishu_docs is False
            assert loaded.permissions.can_use_local_files is False
            assert loaded.permissions.allowed_workspaces == ["demo"]
        finally:
            store2.close()


class TestFeishuClientGroupAndUserPrimitives:
    def test_get_bot_info_success_and_error_resilience(self, test_settings: Settings) -> None:
        captured: list[Any] = []

        class _FakeSdkOk:
            def request(self, req: Any) -> Any:
                captured.append(req)
                body = json.dumps(
                    {
                        "code": 0,
                        "msg": "ok",
                        "bot": {
                            "open_id": "ou_bot_999",
                            "app_name": "Kata Assistant",
                            "activate_status": 2,
                        },
                    }
                ).encode("utf-8")
                return SimpleNamespace(
                    success=lambda: True,
                    code=0,
                    msg="ok",
                    raw=SimpleNamespace(content=body),
                )

        client = LarkFeishuClient(test_settings, sdk_client=_FakeSdkOk())  # type: ignore[arg-type]
        info = client.get_bot_info()
        assert info == {"open_id": "ou_bot_999", "app_name": "Kata Assistant"}
        assert len(captured) == 1
        assert captured[0].uri == "/open-apis/bot/v3/info"

        class _FakeSdkFail:
            def request(self, _req: Any) -> Any:
                return SimpleNamespace(success=lambda: False, code=99991663, msg="permission denied")

        client_fail = LarkFeishuClient(test_settings, sdk_client=_FakeSdkFail())  # type: ignore[arg-type]
        assert client_fail.get_bot_info() == {}

        class _FakeSdkBoom:
            def request(self, _req: Any) -> Any:
                raise RuntimeError("network timeout")

        client_boom = LarkFeishuClient(test_settings, sdk_client=_FakeSdkBoom())  # type: ignore[arg-type]
        assert client_boom.get_bot_info() == {}

    def test_list_chat_messages_normalizes_and_orders_chronologically(
        self, test_settings: Settings
    ) -> None:
        captured_reqs: list[Any] = []

        # Newest-first API response (ByCreateTimeDesc)
        api_items = [
            SimpleNamespace(
                message_id="om_deleted",
                chat_id="oc_team_1",
                deleted=True,
                msg_type="text",
                create_time="1700000004000",
                sender=SimpleNamespace(id="ou_a", id_type="open_id", sender_type="user"),
                body=SimpleNamespace(content=json.dumps({"text": "should be skipped"})),
                mentions=[],
            ),
            SimpleNamespace(
                message_id="om_3",
                chat_id="oc_team_1",
                thread_id="omt_1",
                root_id="om_1",
                parent_id="om_2",
                deleted=False,
                msg_type="interactive",
                create_time="1700000003000",
                sender=SimpleNamespace(
                    id="cli_app", open_bot_id="ou_bot_1", id_type="app_id", sender_type="app"
                ),
                body=SimpleNamespace(
                    content=json.dumps(
                        {
                            "header": {"title": {"content": "Summary"}},
                            "elements": [{"tag": "markdown", "content": "All checks passed."}],
                        }
                    )
                ),
                mentions=[],
            ),
            SimpleNamespace(
                message_id="om_2",
                chat_id="oc_team_1",
                thread_id="",
                root_id="",
                parent_id="",
                deleted=False,
                msg_type="file",
                create_time="1700000002000",
                sender=SimpleNamespace(
                    id="ou_bob", id_type="open_id", sender_type="user", sender_name="Bob"
                ),
                body=SimpleNamespace(content=json.dumps({"file_name": "report.pdf"})),
                mentions=[],
            ),
            SimpleNamespace(
                message_id="om_1",
                chat_id="oc_team_1",
                thread_id="",
                root_id="",
                parent_id="",
                deleted=False,
                msg_type="text",
                create_time="1700000001000",
                sender=SimpleNamespace(
                    id="ou_alice", id_type="open_id", sender_type="user", sender_name="Alice"
                ),
                body=SimpleNamespace(content=json.dumps({"text": "@_user_1 check this"})),
                mentions=[
                    SimpleNamespace(
                        key="@_user_1",
                        id="ou_bob",
                        id_type="open_id",
                        name="Bob",
                        tenant_key="tk_1",
                    )
                ],
            ),
        ]

        def _fake_list(req: Any) -> Any:
            captured_reqs.append(req)
            return SimpleNamespace(
                success=lambda: True,
                data=SimpleNamespace(items=api_items, has_more=False, page_token=""),
            )

        fake_sdk = SimpleNamespace(
            im=SimpleNamespace(v1=SimpleNamespace(message=SimpleNamespace(list=_fake_list)))
        )
        client = LarkFeishuClient(test_settings, sdk_client=fake_sdk)  # type: ignore[arg-type]

        msgs = client.list_chat_messages("oc_team_1", container_id_type="chat", page_size=30)
        assert len(captured_reqs) == 1
        assert captured_reqs[0].container_id == "oc_team_1"
        assert captured_reqs[0].container_id_type == "chat"
        assert captured_reqs[0].sort_type == "ByCreateTimeDesc"
        assert captured_reqs[0].page_size == 30

        # Chronological oldest-first, deleted skipped
        assert [m["message_id"] for m in msgs] == ["om_1", "om_2", "om_3"]
        assert msgs[0]["sender_open_id"] == "ou_alice"
        assert msgs[0]["text"] == "@_user_1 check this"
        assert msgs[0]["created_at_ms"] == 1700000001000
        assert msgs[0]["mentions"] == [
            {
                "key": "@_user_1",
                "name": "Bob",
                "open_id": "ou_bob",
                "user_id": None,
                "union_id": None,
                "tenant_key": "tk_1",
            }
        ]
        assert msgs[1]["text"] == "[文件: report.pdf]"
        assert msgs[2]["sender_type"] == "app"
        assert msgs[2]["sender_open_id"] == "ou_bot_1"
        assert "Summary" in msgs[2]["text"]
        assert "All checks passed." in msgs[2]["text"]
        assert msgs[2]["thread_id"] == "omt_1"

        # Permission denied returns [] without raising
        fake_sdk_denied = SimpleNamespace(
            im=SimpleNamespace(
                v1=SimpleNamespace(
                    message=SimpleNamespace(
                        list=lambda _req: SimpleNamespace(
                            success=lambda: False, code=99991672, msg="no im:message.group_msg"
                        )
                    )
                )
            )
        )
        client_denied = LarkFeishuClient(test_settings, sdk_client=fake_sdk_denied)  # type: ignore[arg-type]
        assert client_denied.list_chat_messages("oc_team_1") == []

    def test_get_user_display_name_success_fallback_and_denied(
        self, test_settings: Settings
    ) -> None:
        captured: list[Any] = []

        def _fake_get(req: Any) -> Any:
            captured.append(req)
            if req.user_id == "ou_alice":
                return SimpleNamespace(
                    success=lambda: True,
                    data=SimpleNamespace(
                        user=SimpleNamespace(name="Alice Chen", nickname="", en_name="Alice")
                    ),
                )
            if req.user_id == "ou_nick":
                return SimpleNamespace(
                    success=lambda: True,
                    data=SimpleNamespace(
                        user=SimpleNamespace(name="", nickname="Bobby", en_name="Bob")
                    ),
                )
            return SimpleNamespace(
                success=lambda: False, code=99991672, msg="no contact:user.base:readonly"
            )

        fake_sdk = SimpleNamespace(
            contact=SimpleNamespace(v3=SimpleNamespace(user=SimpleNamespace(get=_fake_get)))
        )
        client = LarkFeishuClient(test_settings, sdk_client=fake_sdk)  # type: ignore[arg-type]

        assert client.get_user_display_name("ou_alice") == "Alice Chen"
        assert captured[0].user_id_type == "open_id"
        assert client.get_user_display_name("ou_nick") == "Bobby"
        assert client.get_user_display_name("ou_denied") is None
        assert client.get_user_display_name("") is None

        # Exception also returns None cleanly
        fake_sdk_boom = SimpleNamespace(
            contact=SimpleNamespace(
                v3=SimpleNamespace(
                    user=SimpleNamespace(get=lambda _r: (_ for _ in ()).throw(RuntimeError("boom")))
                )
            )
        )
        client_boom = LarkFeishuClient(test_settings, sdk_client=fake_sdk_boom)  # type: ignore[arg-type]
        assert client_boom.get_user_display_name("ou_any") is None


class TestMentionAndEventPrimitives:
    def test_is_bot_mentioned_exact_matching(self) -> None:
        bot_m = {"key": "@_user_1", "name": "KataBot", "open_id": "ou_bot"}
        colleague_m = {"key": "@_user_2", "name": "Alice", "open_id": "ou_alice"}
        all_m = {"key": "@_all", "name": "所有人", "open_id": None}

        assert is_bot_mentioned([], bot_open_id="ou_bot") is False
        # Exact match by open_id
        assert is_bot_mentioned([bot_m], bot_open_id="ou_bot") is True
        assert is_bot_mentioned([colleague_m, bot_m], bot_open_id="ou_bot") is True
        assert is_bot_mentioned([colleague_m], bot_open_id="ou_bot") is False
        assert is_bot_mentioned([all_m], bot_open_id="ou_bot") is False
        # Name collision with different open_id must NOT false-positive when bot_open_id is known
        impostor = {"key": "@_user_3", "name": "KataBot", "open_id": "ou_other"}
        assert is_bot_mentioned([impostor], bot_open_id="ou_bot", bot_name="KataBot") is False

        # Fallback to bot_name (case-insensitive) when bot_open_id is unknown
        assert is_bot_mentioned([bot_m], bot_name="katabot") is True
        assert is_bot_mentioned([colleague_m], bot_name="katabot") is False

        # Legacy fallback when both bot_open_id and bot_name are unknown
        assert is_bot_mentioned([colleague_m]) is True
        assert is_bot_mentioned([]) is False

    def test_strip_bot_mentions_targeted_and_legacy(self) -> None:
        mentions = [
            {"key": "@_user_1", "name": "Bot", "open_id": "ou_bot"},
            {"key": "@_user_2", "name": "Alice", "open_id": "ou_alice"},
            {"key": "@_user_10", "name": "BotAdmin", "open_id": "ou_admin"},
        ]

        # Targeted: strips ONLY bot mention, renders teammates as @<name>, safe on @_user_1 vs @_user_10 and @Bot vs @BotAdmin
        text = "@_user_1 please review @_user_10 and @_user_2's changes\ncontact dev@Bot.io"
        cleaned = strip_bot_mentions(text, mentions, bot_open_id="ou_bot")
        assert cleaned == "please review @BotAdmin and @Alice's changes\ncontact dev@Bot.io"

        # Post message with literal @Bot and @BotAdmin (prefix collision check)
        post_text = "@Bot please ask @BotAdmin and @Alice"
        assert (
            strip_bot_mentions(post_text, mentions, bot_open_id="ou_bot")
            == "please ask @BotAdmin and @Alice"
        )

        # When only a colleague is mentioned, targeted strip keeps @Alice intact
        colleague_only = [{"key": "@_user_1", "name": "Alice", "open_id": "ou_alice"}]
        assert (
            strip_bot_mentions("@_user_1 lunch?", colleague_only, bot_open_id="ou_bot")
            == "@Alice lunch?"
        )

        # Legacy backward compatibility when bot_open_id=""
        assert (
            strip_bot_mentions("@_user_1 hello\nline 2", [mentions[0]]) == "hello\nline 2"
        )
        assert (
            strip_bot_mentions("@Bot /status", [mentions[0]]) == "/status"
        )
        assert (
            strip_bot_mentions("email dev@Bot.io", [mentions[0]]) == "email dev@Bot.io"
        )

    def test_render_mentions_as_names_and_event_timestamp(self) -> None:
        mentions = [
            {"key": "@_user_1", "name": "Alice", "open_id": "ou_alice"},
            {"key": "@_user_10", "name": "Bob", "open_id": "ou_bob"},
            {"key": "@_user_2", "name": "", "open_id": "ou_unnamed"},
            {"key": "@_all", "name": "所有人", "open_id": None},
        ]
        rendered = render_mentions_as_names(
            "@_user_10 synced with @_user_1 and @_user_2, cc @_all",
            mentions,
        )
        assert rendered == "@Bob synced with @Alice and @ou_unnamed, cc @所有人"
        assert render_mentions_as_names("plain text", []) == "plain text"

        raw_evt = SimpleNamespace(
            header=SimpleNamespace(event_id="evt_ts_1"),
            event=SimpleNamespace(
                sender=SimpleNamespace(
                    sender_id=SimpleNamespace(open_id="ou_alice"),
                    sender_type="user",
                ),
                message=SimpleNamespace(
                    message_id="om_ts_1",
                    chat_id="oc_grp_1",
                    chat_type="group",
                    message_type="text",
                    create_time="1700000001234",
                    content=json.dumps({"text": "hello"}),
                    mentions=[],
                ),
            ),
        )
        parsed = parse_im_message_event(raw_evt)
        assert parsed.created_at_ms == 1700000001234


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("context_max_messages", -1),
        ("context_max_messages", 501),
        ("context_max_chars", -1),
        ("context_max_chars", 100001),
    ],
)
def test_group_policy_bounds_validation(field: str, bad_val: int) -> None:
    with pytest.raises(ValueError):
        GroupPolicyConfig(**{field: bad_val})
