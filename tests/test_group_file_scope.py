"""Comprehensive unit tests for Per-Group File Access Scope and P2P Admin Control Plane."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import Client

from feishu_agent.agy.runner import AgyRunner
from feishu_agent.config import (
    FeishuConfig,
    GroupPolicyConfig,
    MemberConfig,
    MemberPermissionOverrides,
    Settings,
    WorkspaceEntry,
    WorkspacesConfig,
    build_effective_permissions,
    load_settings,
    validate_group_allowed_paths,
)
from feishu_agent.feishu.client import LarkFeishuClient
from feishu_agent.mcp_server import create_mcp_server
from feishu_agent.models import ChatSession, EffectiveFileAccess
from feishu_agent.storage.store import StateStore


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    return path


def _extract_json(call_result: Any) -> dict[str, Any]:
    assert call_result.is_error is False, f"Unexpected MCP tool error: {call_result.content}"
    text = call_result.content[0].text
    return json.loads(text)


class _ScopeFakeDocsService:
    """Minimal DocsService fake with optional `.client` for MCP file-scope & control-plane tests."""

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client
        self.mutations: list[dict[str, Any]] = []
        self.sent_images: list[dict[str, Any]] = []

    def list_configured_docs(self) -> list[dict[str, str]]:
        return []

    def upload_image_to_doc(
        self,
        target_or_alias: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        parent_block_id: str | None = None,
    ) -> dict[str, Any]:
        rec = {"op": "upload_image_to_doc", "target": target_or_alias, "path": local_image_path}
        self.mutations.append(rec)
        return {"ok": True, "document_id": "doxcnTest1", "image_block_id": "blk_img_1"}

    def upload_file_to_drive(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        file_name: str = "",
    ) -> dict[str, Any]:
        rec = {"op": "upload_file_to_drive", "path": local_file_path, "folder_token": folder_token}
        self.mutations.append(rec)
        return {
            "status": "ok",
            "file_token": "boxcnTest1",
            "file_name": file_name or Path(local_file_path).name,
            "folder_token": folder_token or "fldcnRoot",
            "size_bytes": Path(local_file_path).stat().st_size,
        }

    def import_file_to_sheet(
        self,
        local_file_path: str,
        *,
        folder_token: str = "",
        title: str = "",
    ) -> dict[str, Any]:
        rec = {"op": "import_file_to_sheet", "path": local_file_path, "title": title}
        self.mutations.append(rec)
        return {
            "status": "ok",
            "spreadsheet_token": "shtcnTest1",
            "folder_token": folder_token or "fldcnRoot",
            "title": title or Path(local_file_path).stem,
        }

    def send_image_to_chat(
        self,
        chat_id: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> dict[str, Any]:
        rec = {"chat_id": chat_id, "path": local_image_path, "caption": caption}
        self.sent_images.append(rec)
        return {"status": "ok", "image_key": "img_v3_test", "message_id": "om_img_test"}


# ---------------------------------------------------------------------------
# 1. Config, Path Validation & EffectiveFileAccess Resolution
# ---------------------------------------------------------------------------


class TestGroupFileScopeConfig:
    def test_validate_group_allowed_paths_rules(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_home = tmp_path / "fake_home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))

        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        reg_file = tmp_path / "notes.txt"
        reg_file.write_text("hello", encoding="utf-8")

        # Normalizes, deduplicates, and expands ~
        home_proj = fake_home / "project"
        home_proj.mkdir()
        res = validate_group_allowed_paths(
            [str(dir_a), str(dir_a / "."), "~/project", "", "   ", str(dir_b)],
            require_existing=True,
        )
        assert res == [str(dir_a.resolve()), str(home_proj.resolve()), str(dir_b.resolve())]

        # Non-existing path allowed when require_existing=False, rejected when True
        missing = tmp_path / "not_created_yet"
        assert validate_group_allowed_paths([str(missing)], require_existing=False) == [
            str(missing.resolve())
        ]
        with pytest.raises(ValueError, match="does not exist"):
            validate_group_allowed_paths([str(missing)], require_existing=True)

        # Regular file rejected
        with pytest.raises(ValueError, match="must be a directory"):
            validate_group_allowed_paths([str(reg_file)], require_existing=True)
        with pytest.raises(ValueError, match="must be a directory"):
            validate_group_allowed_paths([str(reg_file)], require_existing=False)

        # Rejects filesystem root and sensitive system/credential directories (and subdirs)
        (fake_home / ".ssh" / "sub").mkdir(parents=True)
        (fake_home / ".gnupg").mkdir()
        (fake_home / ".aws").mkdir()
        (fake_home / ".config" / "gcloud").mkdir(parents=True)

        for bad in (
            "/",
            "/etc",
            "/etc/ssh",
            "/root",
            "/proc",
            "/sys",
            "~/.ssh",
            "~/.ssh/sub",
            "~/.gnupg",
            "~/.aws",
            "~/.config/gcloud",
        ):
            with pytest.raises(ValueError, match="not permitted"):
                validate_group_allowed_paths([bad], require_existing=False)

        # Symlink pointing to sensitive dir or root is also rejected after resolve()
        sym_ssh = tmp_path / "innocent_link"
        sym_ssh.symlink_to(fake_home / ".ssh")
        with pytest.raises(ValueError, match="not permitted"):
            validate_group_allowed_paths([str(sym_ssh)], require_existing=True)

        sym_root = tmp_path / "root_link"
        sym_root.symlink_to(Path("/"))
        with pytest.raises(ValueError, match="not permitted"):
            validate_group_allowed_paths([str(sym_root)], require_existing=True)

    def test_group_policy_yaml_and_runtime_override_merging(self, tmp_path: Path) -> None:
        ws_dir = tmp_path / "ws_main"
        ws_dir.mkdir()
        extra_dir = tmp_path / "extra_ro"
        extra_dir.mkdir()
        override_dir = tmp_path / "override_dir"
        override_dir.mkdir()

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            f"""
feishu:
  allowed_open_ids: ["ou_test_admin"]
  groups:
    "*":
      file_scope: "none"
      enforce_scope_for_admins: true
    oc_test_group:
      name: "Docs Review"
      allow_all_members: true
      default_member_role: member
      default_member_overrides:
        can_use_local_files: true
      file_scope: "workspace_ro"
      allowed_paths:
        - "{extra_dir}"
      enforce_scope_for_admins: true
workspaces:
  default: main
  items:
    main:
      path: "{ws_dir}"
""",
            encoding="utf-8",
        )
        settings = load_settings(cfg_path)
        policy = settings.get_group_policy("oc_test_group")
        assert policy is not None
        assert policy.file_scope == "workspace_ro"
        assert policy.allowed_paths == [str(extra_dir.resolve())]
        assert policy.enforce_scope_for_admins is True
        assert policy.default_member_overrides.can_use_local_files is True

        # Wildcard inheritance for another group
        inherited = settings.get_group_policy("oc_other_group")
        assert inherited is not None
        assert inherited.file_scope == "none"

        # Runtime override updates file_scope, allowed_paths, enforce_scope_for_admins, default_member_overrides
        merged = settings.get_group_policy(
            "oc_test_group",
            runtime_override={
                "file_scope": "workspace_rw",
                "allowed_paths": [str(override_dir)],
                "enforce_scope_for_admins": False,
                "default_member_overrides": {"can_use_local_files": False},
            },
        )
        assert merged is not None
        assert merged.file_scope == "workspace_rw"
        assert merged.allowed_paths == [str(override_dir.resolve())]
        assert merged.enforce_scope_for_admins is False
        assert merged.default_member_overrides.can_use_local_files is False

        # Passing allowed_paths=[] clears YAML allowed_paths
        cleared = settings.get_group_policy(
            "oc_test_group",
            runtime_override={"allowed_paths": []},
        )
        assert cleared is not None
        assert cleared.allowed_paths == []

    def test_resolve_group_effective_file_access_matrix(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        ws_dir = tmp_path / "ws_alpha"
        ws_dir.mkdir()
        custom_a = tmp_path / "custom_a"
        custom_b = tmp_path / "custom_b"
        custom_a.mkdir()
        custom_b.mkdir()
        ws_inside_a = custom_a / "sub_ws"
        ws_inside_a.mkdir()

        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_test_admin"],
                    groups={
                        "oc_none": GroupPolicyConfig(file_scope="none"),
                        "oc_ro": GroupPolicyConfig(
                            file_scope="workspace_ro",
                            enforce_scope_for_admins=True,
                            allow_all_members=True,
                            default_member_role="member",
                            default_member_overrides=MemberPermissionOverrides(
                                can_use_local_files=True
                            ),
                        ),
                        "oc_ro_exempt_admin": GroupPolicyConfig(
                            file_scope="workspace_ro",
                            enforce_scope_for_admins=False,
                        ),
                        "oc_ro_paths": GroupPolicyConfig(
                            file_scope="workspace_ro",
                            allowed_paths=[str(custom_a), str(custom_b)],
                            enforce_scope_for_admins=True,
                        ),
                        "oc_rw": GroupPolicyConfig(
                            file_scope="workspace_rw",
                            enforce_scope_for_admins=True,
                        ),
                        "oc_unrestricted": GroupPolicyConfig(file_scope="unrestricted"),
                        "oc_default": GroupPolicyConfig(file_scope=""),
                    },
                )
            }
        )

        admin = build_effective_permissions("admin")
        trusted = build_effective_permissions("trusted_member")
        member = build_effective_permissions("member")
        member_with_files = build_effective_permissions(
            "member",
            overrides={"can_use_local_files": True},
        )

        # 1. P2P NEVER applies group ceiling (even if chat_id matches a restricted group)
        p2p_admin = settings.resolve_group_effective_file_access(
            chat_id="oc_none",
            chat_type="p2p",
            permissions=admin,
            workspace_path=ws_dir,
        )
        assert p2p_admin.scope == "unrestricted"
        assert p2p_admin.is_group_turn is False
        assert p2p_admin.enforced_by_group is False
        assert p2p_admin.restrict_to_allowed_dirs is False
        assert p2p_admin.can_read_files is True
        assert p2p_admin.can_write_files is True
        assert p2p_admin.can_run_commands is True

        p2p_member = settings.resolve_group_effective_file_access(
            chat_id="oc_ro",
            chat_type="p2p",
            permissions=member,
            workspace_path=ws_dir,
        )
        assert p2p_member.is_group_turn is False
        assert p2p_member.enforced_by_group is False
        assert p2p_member.scope == "none"
        assert p2p_member.can_read_files is False
        assert p2p_member.restrict_to_allowed_dirs is True

        # 2. Group file_scope="none" blocks admin & trusted_member
        for perms in (admin, trusted, member, None):
            fa = settings.resolve_group_effective_file_access(
                chat_id="oc_none::thread::om_1",
                chat_type="group",
                permissions=perms,
                workspace_path=ws_dir,
            )
            assert fa.scope == "none"
            assert fa.can_read_files is False
            assert fa.can_write_files is False
            assert fa.can_run_commands is False
            assert fa.restrict_to_allowed_dirs is True
            assert fa.is_group_turn is True
            assert fa.enforced_by_group is True

        # 3. Group file_scope="workspace_ro" (enforce_scope_for_admins=True)
        ro_admin = settings.resolve_group_effective_file_access(
            chat_id="oc_ro",
            chat_type="group",
            permissions=admin,
            workspace_path=ws_dir,
        )
        assert ro_admin.scope == "workspace_ro"
        assert ro_admin.can_read_files is True
        assert ro_admin.can_write_files is False
        assert ro_admin.can_run_commands is False
        assert ro_admin.restrict_to_allowed_dirs is True
        assert ro_admin.enforced_by_group is True

        # trusted_member intersected: commands & writes hard-denied!
        ro_trusted = settings.resolve_group_effective_file_access(
            chat_id="oc_ro",
            chat_type="group",
            permissions=trusted,
            workspace_path=ws_dir,
        )
        assert ro_trusted.can_read_files is True
        assert ro_trusted.can_write_files is False
        assert ro_trusted.can_run_commands is False
        assert ro_trusted.enforced_by_group is True

        # plain member (can_use_local_files=False) MUST NOT be escalated!
        ro_member = settings.resolve_group_effective_file_access(
            chat_id="oc_ro",
            chat_type="group",
            permissions=member,
            workspace_path=ws_dir,
        )
        assert ro_member.can_read_files is False
        assert ro_member.can_write_files is False
        assert ro_member.can_run_commands is False
        assert ro_member.enforced_by_group is True

        # member with default_member_overrides.can_use_local_files=True -> read-only!
        ro_mem_files = settings.resolve_group_effective_file_access(
            chat_id="oc_ro",
            chat_type="group",
            permissions=member_with_files,
            workspace_path=ws_dir,
        )
        assert ro_mem_files.can_read_files is True
        assert ro_mem_files.can_write_files is False
        assert ro_mem_files.can_run_commands is False

        # 4. enforce_scope_for_admins=False exempts admin but still restricts non-admin
        ro_adm_exempt = settings.resolve_group_effective_file_access(
            chat_id="oc_ro_exempt_admin",
            chat_type="group",
            permissions=admin,
            workspace_path=ws_dir,
        )
        assert ro_adm_exempt.scope == "unrestricted"
        assert ro_adm_exempt.enforced_by_group is False
        assert ro_adm_exempt.restrict_to_allowed_dirs is False
        assert ro_adm_exempt.is_group_turn is True

        ro_tm_still_capped = settings.resolve_group_effective_file_access(
            chat_id="oc_ro_exempt_admin",
            chat_type="group",
            permissions=trusted,
            workspace_path=ws_dir,
        )
        assert ro_tm_still_capped.scope == "workspace_ro"
        assert ro_tm_still_capped.enforced_by_group is True
        assert ro_tm_still_capped.can_write_files is False
        assert ro_tm_still_capped.can_run_commands is False

        # 5. allowed_paths overrides workspace when ws_dir is outside allowed_paths
        ro_paths_outside = settings.resolve_group_effective_file_access(
            chat_id="oc_ro_paths",
            chat_type="group",
            permissions=admin,
            workspace_path=ws_dir,
        )
        assert ro_paths_outside.allowed_dirs == [str(custom_a.resolve()), str(custom_b.resolve())]
        assert ro_paths_outside.primary_workspace == str(custom_a.resolve())

        # When workspace_path is inside one of allowed_dirs, primary_workspace preserves workspace_path
        ro_paths_inside = settings.resolve_group_effective_file_access(
            chat_id="oc_ro_paths",
            chat_type="group",
            permissions=admin,
            workspace_path=ws_inside_a,
        )
        assert ro_paths_inside.primary_workspace == str(ws_inside_a.resolve())

        # 6. file_scope="workspace_rw" intersects member capabilities
        rw_admin = settings.resolve_group_effective_file_access(
            chat_id="oc_rw",
            chat_type="group",
            permissions=admin,
            workspace_path=ws_dir,
        )
        assert rw_admin.scope == "workspace_rw"
        assert rw_admin.can_read_files is True
        assert rw_admin.can_write_files is True
        assert rw_admin.can_run_commands is True
        assert rw_admin.restrict_to_allowed_dirs is True
        assert rw_admin.enforced_by_group is True

        rw_mem_files = settings.resolve_group_effective_file_access(
            chat_id="oc_rw",
            chat_type="group",
            permissions=member_with_files,
            workspace_path=ws_dir,
        )
        assert rw_mem_files.can_read_files is True
        assert rw_mem_files.can_write_files is True
        assert rw_mem_files.can_run_commands is False

        # 7. file_scope="" and "unrestricted" keep legacy RBAC (enforced_by_group=False)
        for cid in ("oc_unrestricted", "oc_default"):
            unres = settings.resolve_group_effective_file_access(
                chat_id=cid,
                chat_type="group",
                permissions=admin,
                workspace_path=ws_dir,
            )
            assert unres.scope == "unrestricted"
            assert unres.enforced_by_group is False
            assert unres.restrict_to_allowed_dirs is False
            assert unres.is_group_turn is True


# ---------------------------------------------------------------------------
# 2. AgyRunner CLI & --settings Boundary Enforcement
# ---------------------------------------------------------------------------


class TestAgyRunnerFileScopeEnforcement:
    def _make_runner(self, test_settings: Settings, global_extra: Path) -> AgyRunner:
        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={
                        "mode": "accept-edits",
                        "sandbox": False,
                        "dangerously_skip_permissions": True,
                        "allow_all_local_files": True,
                        "add_dirs": [str(global_extra)],
                        "extra_permission_allows": ["command(git)"],
                    }
                )
            }
        )
        return AgyRunner(settings)

    def _parse_settings(self, cmd: list[str]) -> dict[str, Any]:
        return json.loads(cmd[cmd.index("--settings") + 1])

    def _extract_add_dirs(self, cmd: list[str]) -> list[str]:
        out: list[str] = []
        for idx, tok in enumerate(cmd):
            if tok == "--add-dir" and idx + 1 < len(cmd):
                out.append(cmd[idx + 1])
        return out

    def test_p2p_admin_unrestricted_vs_unrestricted_group_admin_write_block(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        global_extra = tmp_path / "global_extra"
        global_extra.mkdir()
        runner = self._make_runner(test_settings, global_extra)
        admin = build_effective_permissions("admin")

        # P2P admin: 100% unrestricted fast path, zero denies
        p2p_fa = EffectiveFileAccess(
            scope="unrestricted",
            allowed_dirs=[str(ws.resolve())],
            primary_workspace=str(ws.resolve()),
            can_read_files=True,
            can_write_files=True,
            can_run_commands=True,
            restrict_to_allowed_dirs=False,
            is_group_turn=False,
            enforced_by_group=False,
        )
        cmd_p2p = runner.build_command(
            prompt="restrict group X",
            permissions=admin,
            workspace_path=ws,
            file_access=p2p_fa,
        )
        assert "--dangerously-skip-permissions" in cmd_p2p
        assert self._extract_add_dirs(cmd_p2p) == [str(global_extra.resolve())]
        p2p_settings = self._parse_settings(cmd_p2p)
        assert "deny" not in p2p_settings["permissions"]

        # Unrestricted group admin: STILL hard-denies update_group_policy & update_group_member_role!
        grp_unres_fa = p2p_fa.model_copy(update={"is_group_turn": True})
        cmd_grp_unres = runner.build_command(
            prompt="hello group",
            permissions=admin,
            workspace_path=ws,
            file_access=grp_unres_fa,
        )
        grp_settings = self._parse_settings(cmd_grp_unres)
        assert set(grp_settings["permissions"]["deny"]) == {
            "mcp(feishu-docs/update_group_policy)",
            "mcp(feishu-docs/update_group_member_role)",
        }

    def test_workspace_ro_workspace_rw_and_none_scopes(
        self,
        test_settings: Settings,
        tmp_path: Path,
    ) -> None:
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        global_extra = tmp_path / "global_extra"
        for d in (dir_a, dir_b, global_extra):
            d.mkdir()

        runner = self._make_runner(test_settings, global_extra)
        admin = build_effective_permissions("admin")

        # 1. Admin in workspace_ro group with 2 allowed dirs
        ro_fa = EffectiveFileAccess(
            scope="workspace_ro",
            allowed_dirs=[str(dir_a.resolve()), str(dir_b.resolve())],
            primary_workspace=str(dir_a.resolve()),
            can_read_files=True,
            can_write_files=False,
            can_run_commands=False,
            restrict_to_allowed_dirs=True,
            is_group_turn=True,
            enforced_by_group=True,
        )
        cmd_ro = runner.build_command(
            prompt="read files",
            permissions=admin,
            workspace_path=dir_a,
            file_access=ro_fa,
        )
        assert "--dangerously-skip-permissions" not in cmd_ro
        assert cmd_ro[cmd_ro.index("--mode") + 1] == "plan"
        # Only extra allowed dir (dir_b), NEVER global_extra!
        assert self._extract_add_dirs(cmd_ro) == [str(dir_b.resolve())]

        ro_cfg = self._parse_settings(cmd_ro)
        assert ro_cfg["allowNonWorkspaceAccess"] is False
        assert ro_cfg["toolPermission"] == "request-review"
        ro_allow = set(ro_cfg["permissions"]["allow"])
        assert f"read_file({dir_a.resolve()})" in ro_allow
        assert f"read_file({dir_b.resolve()})" in ro_allow
        assert "read_file(*)" not in ro_allow
        assert f"write_file({dir_a.resolve()})" not in ro_allow
        assert "command(*)" not in ro_allow

        ro_deny = set(ro_cfg["permissions"]["deny"])
        assert {
            "write_file(*)",
            "command(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(feishu-docs/upload_image_to_doc)",
            "mcp(feishu-docs/upload_file_to_drive)",
            "mcp(feishu-docs/import_file_to_sheet)",
            "mcp(feishu-docs/list_local_conversations)",
            "mcp(feishu-docs/read_local_conversation)",
            "mcp(feishu-docs/send_to_local_conversation)",
            "mcp(feishu-docs/update_group_policy)",
            "mcp(feishu-docs/update_group_member_role)",
        } <= ro_deny
        # send_image_to_chat stays allowed (enforced strictly to allowed_dirs by MCP)
        assert "mcp(feishu-docs/send_image_to_chat)" not in ro_deny
        # Admin read-only inspection tools stay available
        assert "mcp(feishu-docs/list_managed_groups)" not in ro_deny
        assert "mcp(feishu-docs/get_group_policy)" not in ro_deny

        # 2. Group member with +files in workspace_ro: denied ALL group admin tools too!
        mem_files = build_effective_permissions("member", overrides={"can_use_local_files": True})
        cmd_mem_ro = runner.build_command(
            prompt="inspect repo",
            permissions=mem_files,
            workspace_path=dir_a,
            file_access=ro_fa,
        )
        mem_ro_cfg = self._parse_settings(cmd_mem_ro)
        mem_ro_deny = set(mem_ro_cfg["permissions"]["deny"])
        assert {
            "write_file(*)",
            "command(*)",
            "mcp(feishu-docs/list_managed_groups)",
            "mcp(feishu-docs/get_group_policy)",
            "mcp(feishu-docs/update_group_policy)",
            "mcp(feishu-docs/update_group_member_role)",
            "mcp(feishu-docs/upload_image_to_doc)",
            "mcp(feishu-docs/upload_file_to_drive)",
            "mcp(feishu-docs/import_file_to_sheet)",
        } <= mem_ro_deny

        # 3. Admin in file_scope="none" group
        none_fa = EffectiveFileAccess(
            scope="none",
            allowed_dirs=[str(dir_a.resolve())],
            primary_workspace=str(dir_a.resolve()),
            can_read_files=False,
            can_write_files=False,
            can_run_commands=False,
            restrict_to_allowed_dirs=True,
            is_group_turn=True,
            enforced_by_group=True,
        )
        cmd_none = runner.build_command(
            prompt="chat only",
            permissions=admin,
            workspace_path=dir_a,
            file_access=none_fa,
        )
        assert "--dangerously-skip-permissions" not in cmd_none
        assert self._extract_add_dirs(cmd_none) == []
        assert cmd_none[cmd_none.index("--mode") + 1] == "plan"
        none_cfg = self._parse_settings(cmd_none)
        assert none_cfg["allowNonWorkspaceAccess"] is False
        none_deny = set(none_cfg["permissions"]["deny"])
        assert {
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(feishu-docs/send_image_to_chat)",
            "mcp(feishu-docs/upload_image_to_doc)",
            "mcp(feishu-docs/upload_file_to_drive)",
            "mcp(feishu-docs/import_file_to_sheet)",
            "mcp(feishu-docs/list_local_conversations)",
            "mcp(feishu-docs/read_local_conversation)",
            "mcp(feishu-docs/send_to_local_conversation)",
            "mcp(feishu-docs/update_group_policy)",
            "mcp(feishu-docs/update_group_member_role)",
        } <= none_deny

        # 4. Admin in workspace_rw group
        rw_fa = EffectiveFileAccess(
            scope="workspace_rw",
            allowed_dirs=[str(dir_a.resolve()), str(dir_b.resolve())],
            primary_workspace=str(dir_a.resolve()),
            can_read_files=True,
            can_write_files=True,
            can_run_commands=True,
            restrict_to_allowed_dirs=True,
            is_group_turn=True,
            enforced_by_group=True,
        )
        cmd_rw = runner.build_command(
            prompt="edit file",
            permissions=admin,
            workspace_path=dir_a,
            file_access=rw_fa,
        )
        assert "--dangerously-skip-permissions" not in cmd_rw
        assert self._extract_add_dirs(cmd_rw) == [str(dir_b.resolve())]
        assert cmd_rw[cmd_rw.index("--mode") + 1] == "accept-edits"
        rw_cfg = self._parse_settings(cmd_rw)
        assert rw_cfg["allowNonWorkspaceAccess"] is False
        rw_allow = set(rw_cfg["permissions"]["allow"])
        assert {
            f"read_file({dir_a.resolve()})",
            f"read_file({dir_b.resolve()})",
            f"write_file({dir_a.resolve()})",
            f"write_file({dir_b.resolve()})",
            "command(*)",
        } <= rw_allow
        rw_deny = set(rw_cfg["permissions"]["deny"])
        assert {
            "execute_url(*)",
            "download_url(*)",
            "mcp(feishu-docs/list_local_conversations)",
            "mcp(feishu-docs/read_local_conversation)",
            "mcp(feishu-docs/send_to_local_conversation)",
            "mcp(feishu-docs/update_group_policy)",
            "mcp(feishu-docs/update_group_member_role)",
        } <= rw_deny


# ---------------------------------------------------------------------------
# 3. Store Migration, Known Group Discovery & Feishu Client list_bot_chats
# ---------------------------------------------------------------------------


class TestStoreAndClientExtensions:
    def test_active_turn_file_scope_migration_and_persistence(self, tmp_path: Path) -> None:
        db_path = tmp_path / "legacy_turns.db"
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
                role TEXT NOT NULL DEFAULT 'admin',
                permissions_json TEXT,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            INSERT INTO active_turns VALUES (
                'turn_old_1', 'oc_legacy', 'ou_test_admin', 'demo', 'diary',
                NULL, 0, 'admin', NULL, '2026-01-01T00:00:00+00:00', '2099-01-01T00:00:00+00:00'
            );
            """
        )
        conn.close()

        store = StateStore(db_path)
        try:
            legacy = store.get_active_turn("turn_old_1")
            assert legacy is not None
            assert legacy.chat_type == ""
            assert legacy.file_scope == ""
            assert legacy.allowed_paths == []

            created = store.create_active_turn(
                chat_id="oc_test_group",
                requester_open_id="ou_test_admin",
                workspace_name="demo",
                doc_alias="diary",
                chat_type="group",
                file_scope="workspace_ro",
                allowed_paths=["/tmp/dir_a", "/tmp/dir_b"],
            )
            assert created.chat_type == "group"
            assert created.file_scope == "workspace_ro"
            assert created.allowed_paths == ["/tmp/dir_a", "/tmp/dir_b"]
        finally:
            store.close()

        store2 = StateStore(db_path)
        try:
            loaded = store2.get_active_turn(created.turn_token)
            assert loaded is not None
            assert loaded.chat_type == "group"
            assert loaded.file_scope == "workspace_ro"
            assert loaded.allowed_paths == ["/tmp/dir_a", "/tmp/dir_b"]
        finally:
            store2.close()

    def test_list_group_policy_overrides_and_known_group_chat_ids(
        self,
        state_store: StateStore,
    ) -> None:
        state_store.set_group_policy_override("oc_from_override", {"file_scope": "workspace_ro"})
        state_store.record_group_message(
            message_id="om_1",
            chat_id="oc_from_msg",
            content="hello",
            created_at_ms=1700000001000,
        )
        state_store.set_group_context_cursor("oc_from_cursor::thread::om_2", 1700000002000, "om_2")
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_from_thread::thread::om_root",
                workspace_name="demo",
                doc_alias="diary",
                updated_at="2026-01-01T00:00:00+00:00",
            )
        )
        # Plain P2P session without thread/topic should NOT appear in known group chat IDs
        state_store.upsert_session(
            ChatSession(
                chat_id="oc_p2p_private",
                workspace_name="demo",
                doc_alias="diary",
                updated_at="2026-01-01T00:00:00+00:00",
            )
        )

        overrides = state_store.list_group_policy_overrides()
        assert overrides == {"oc_from_override": {"file_scope": "workspace_ro"}}

        known = state_store.list_known_group_chat_ids()
        assert known == [
            "oc_from_cursor",
            "oc_from_msg",
            "oc_from_override",
            "oc_from_thread",
        ]
        assert "oc_p2p_private" not in known

    def test_list_bot_chats_pagination_and_error_resilience(
        self,
        test_settings: Settings,
    ) -> None:
        captured_tokens: list[str] = []

        def _fake_list(req: Any) -> Any:
            tok = str(getattr(req, "page_token", "") or "")
            captured_tokens.append(tok)
            if not tok:
                return SimpleNamespace(
                    success=lambda: True,
                    data=SimpleNamespace(
                        items=[
                            SimpleNamespace(
                                chat_id="oc_grp_1",
                                name="Engineering",
                                description="Dev team",
                                chat_mode="group",
                                owner_id="ou_owner_1",
                            ),
                            SimpleNamespace(
                                chat_id="oc_p2p_skip",
                                name="Private",
                                description="",
                                chat_mode="p2p",
                                owner_id="ou_owner_1",
                            ),
                        ],
                        has_more=True,
                        page_token="tok_page_2",
                    ),
                )
            return SimpleNamespace(
                success=lambda: True,
                data=SimpleNamespace(
                    items=[
                        SimpleNamespace(
                            chat_id="oc_grp_2",
                            name="Design",
                            description="UI reviews",
                            chat_mode="topic",
                            owner_id="ou_owner_2",
                        )
                    ],
                    has_more=False,
                    page_token="",
                ),
            )

        fake_sdk = SimpleNamespace(
            im=SimpleNamespace(v1=SimpleNamespace(chat=SimpleNamespace(list=_fake_list)))
        )
        client = LarkFeishuClient(test_settings, sdk_client=fake_sdk)  # type: ignore[arg-type]
        chats = client.list_bot_chats(page_size=20, max_pages=4)
        assert captured_tokens == ["", "tok_page_2"]
        assert chats == [
            {
                "chat_id": "oc_grp_1",
                "name": "Engineering",
                "description": "Dev team",
                "chat_mode": "group",
                "owner_id": "ou_owner_1",
            },
            {
                "chat_id": "oc_grp_2",
                "name": "Design",
                "description": "UI reviews",
                "chat_mode": "topic",
                "owner_id": "ou_owner_2",
            },
        ]

        # Graceful fallback on API permission denied
        denied_sdk = SimpleNamespace(
            im=SimpleNamespace(
                v1=SimpleNamespace(
                    chat=SimpleNamespace(
                        list=lambda _r: SimpleNamespace(
                            success=lambda: False, code=99991672, msg="no im:chat:readonly"
                        )
                    )
                )
            )
        )
        client_denied = LarkFeishuClient(test_settings, sdk_client=denied_sdk)  # type: ignore[arg-type]
        assert client_denied.list_bot_chats() == []


# ---------------------------------------------------------------------------
# 4. MCP Local-File Boundaries & 4 Admin Control-Plane Tools
# ---------------------------------------------------------------------------


class TestMcpFileScopeAndAdminControlPlane:
    async def test_mcp_local_file_tools_enforce_group_file_scopes_and_sensitive_files(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_home = tmp_path / "fake_home"
        (fake_home / ".ssh").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(fake_home))

        allowed_dir = tmp_path / "allowed_ws"
        allowed_dir.mkdir()
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        extra_img_dir = tmp_path / "extra_img_dir"
        extra_img_dir.mkdir()
        brain_dir = tmp_path / "app_data" / "brain" / "conv_1"

        allowed_png = _write_png(allowed_dir / "chart.png")
        allowed_csv = allowed_dir / "metrics.csv"
        allowed_csv.write_text("k,v\na,1\n", encoding="utf-8")

        outside_png = _write_png(outside_dir / "secret.png")
        outside_csv = outside_dir / "secret.csv"
        outside_csv.write_text("secret,1\n", encoding="utf-8")
        extra_png = _write_png(extra_img_dir / "extra.png")
        brain_png = _write_png(brain_dir / "brain.png")

        # Symlink inside allowed_dir escaping to outside_dir
        sym_escape_png = allowed_dir / "escape.png"
        sym_escape_png.symlink_to(outside_png)
        sym_escape_csv = allowed_dir / "escape.csv"
        sym_escape_csv.symlink_to(outside_csv)

        # Sensitive files placed directly inside allowed_dir
        env_file = allowed_dir / ".env"
        env_file.write_text("SECRET=1\n", encoding="utf-8")
        cfg_file = allowed_dir / "config.yaml"
        cfg_file.write_text("feishu: {}\n", encoding="utf-8")
        db_file = allowed_dir / "state.db"
        db_file.write_bytes(b"SQLite format 3\x00" + b"\x00" * 32)
        ssh_key = allowed_dir / "id_rsa"
        ssh_key.write_text("PRIVATE KEY", encoding="utf-8")

        settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(update={"allow_all_local_files": True}),
                "feishu": test_settings.feishu.model_copy(
                    update={"send_image_allowed_dirs": [str(extra_img_dir)]}
                ),
                "conversations": test_settings.conversations.model_copy(
                    update={"app_data_dirs": [str(tmp_path / "app_data")]}
                ),
                "workspaces": WorkspacesConfig(
                    default="allowed",
                    items={"allowed": WorkspaceEntry(path=str(allowed_dir))},
                ),
            }
        )
        docs = _ScopeFakeDocsService(settings)
        server = create_mcp_server(settings, docs_service=docs, store=state_store)

        admin_perms = build_effective_permissions("admin")
        turn_none = state_store.create_active_turn(
            chat_id="oc_grp_none",
            requester_open_id="ou_test_admin",
            workspace_name="allowed",
            doc_alias="diary",
            role="admin",
            permissions=admin_perms,
            chat_type="group",
            file_scope="none",
            allowed_paths=[str(allowed_dir)],
        )
        turn_ro = state_store.create_active_turn(
            chat_id="oc_grp_ro",
            requester_open_id="ou_test_admin",
            workspace_name="allowed",
            doc_alias="diary",
            role="admin",
            permissions=admin_perms,
            chat_type="group",
            file_scope="workspace_ro",
            allowed_paths=[str(allowed_dir)],
        )
        turn_rw = state_store.create_active_turn(
            chat_id="oc_grp_rw",
            requester_open_id="ou_test_admin",
            workspace_name="allowed",
            doc_alias="diary",
            role="admin",
            permissions=admin_perms,
            chat_type="group",
            file_scope="workspace_rw",
            allowed_paths=[str(allowed_dir)],
        )

        # Turn-specific media image for workspace_ro
        turn_ro_media = _write_png(settings.resolved_media_dir / turn_ro.turn_token / "in.png")

        async with Client(server) as client:
            # --- 1. file_scope="none" denies ALL 4 tools even for admin ---
            for tool_name, args in (
                ("send_image_to_chat", {"local_image_path": str(allowed_png), "turn_token": turn_none.turn_token}),
                ("upload_image_to_doc", {"target_or_alias": "diary", "local_image_path": str(allowed_png), "turn_token": turn_none.turn_token}),
                ("upload_file_to_drive", {"local_file_path": str(allowed_csv), "turn_token": turn_none.turn_token}),
                ("import_file_to_sheet", {"local_file_path": str(allowed_csv), "turn_token": turn_none.turn_token}),
            ):
                res = await client.call_tool(tool_name, args)
                assert res.is_error is True, f"{tool_name} should be blocked in file_scope='none'"
                assert "file_scope is 'none'" in res.content[0].text

            # --- 2. file_scope="workspace_ro" denies upload/import; restricts send_image_to_chat ---
            for tool_name, args in (
                ("upload_image_to_doc", {"target_or_alias": "diary", "local_image_path": str(allowed_png), "turn_token": turn_ro.turn_token}),
                ("upload_file_to_drive", {"local_file_path": str(allowed_csv), "turn_token": turn_ro.turn_token}),
                ("import_file_to_sheet", {"local_file_path": str(allowed_csv), "turn_token": turn_ro.turn_token}),
            ):
                res = await client.call_tool(tool_name, args)
                assert res.is_error is True, f"{tool_name} should be blocked in workspace_ro"
                assert "workspace_ro" in res.content[0].text

            # send_image_to_chat ALLOWED inside allowed_dir & turn_media_dir
            ok_img = _extract_json(
                await client.call_tool(
                    "send_image_to_chat",
                    {"local_image_path": str(allowed_png), "turn_token": turn_ro.turn_token},
                )
            )
            assert ok_img["status"] == "ok"
            ok_media = _extract_json(
                await client.call_tool(
                    "send_image_to_chat",
                    {"local_image_path": str(turn_ro_media), "turn_token": turn_ro.turn_token},
                )
            )
            assert ok_media["status"] == "ok"

            # send_image_to_chat REJECTED for global send_image_allowed_dirs, brain/, outside, traversal, symlink!
            traversal_path = f"{allowed_dir}/../outside_dir/secret.png"
            for bad_img in (extra_png, brain_png, outside_png, sym_escape_png, traversal_path):
                res = await client.call_tool(
                    "send_image_to_chat",
                    {"local_image_path": str(bad_img), "turn_token": turn_ro.turn_token},
                )
                assert res.is_error is True, f"Expected {bad_img} rejected in workspace_ro"
                assert "workspace_ro" in res.content[0].text

            # --- 3. file_scope="workspace_rw" allows strictly inside allowed_dir, blocks escape & sensitive ---
            ok_drive = _extract_json(
                await client.call_tool(
                    "upload_file_to_drive",
                    {"local_file_path": str(allowed_csv), "turn_token": turn_rw.turn_token},
                )
            )
            assert ok_drive["status"] == "ok"
            ok_sheet = _extract_json(
                await client.call_tool(
                    "import_file_to_sheet",
                    {"local_file_path": str(allowed_csv), "turn_token": turn_rw.turn_token},
                )
            )
            assert ok_sheet["status"] == "ok"

            # Outside & symlink escape blocked even for admin with allow_all_local_files=True!
            for bad_file in (outside_csv, sym_escape_csv, f"{allowed_dir}/../outside_dir/secret.csv"):
                res = await client.call_tool(
                    "upload_file_to_drive",
                    {"local_file_path": str(bad_file), "turn_token": turn_rw.turn_token},
                )
                assert res.is_error is True, f"Expected {bad_file} rejected in workspace_rw"
                assert "workspace_rw" in res.content[0].text

            # Sensitive files inside allowed_dir MUST still be blocked!
            for sens in (env_file, cfg_file, db_file, ssh_key):
                res = await client.call_tool(
                    "upload_file_to_drive",
                    {"local_file_path": str(sens), "turn_token": turn_rw.turn_token},
                )
                assert res.is_error is True, f"Expected sensitive file {sens.name} blocked"
                assert "protected secret/state file" in res.content[0].text

    async def test_mcp_admin_control_plane_tools_and_group_turn_hard_block(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_home = tmp_path / "fake_home"
        (fake_home / ".ssh").mkdir(parents=True)
        monkeypatch.setenv("HOME", str(fake_home))

        ws_alpha = tmp_path / "ws_alpha"
        ws_beta = tmp_path / "ws_beta"
        custom_dir = tmp_path / "shared_docs"
        for d in (ws_alpha, ws_beta, custom_dir):
            d.mkdir()
        not_a_dir = tmp_path / "plain.txt"
        not_a_dir.write_text("x", encoding="utf-8")

        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_super_admin"],
                    groups={
                        "oc_alpha": GroupPolicyConfig(
                            name="Alpha Team",
                            workspace="alpha",
                            allow_all_members=True,
                            default_member_role="member",
                        ),
                        "oc_dup_1": GroupPolicyConfig(name="Sync Room"),
                        "oc_dup_2": GroupPolicyConfig(name="Sync Room"),
                    },
                ),
                "workspaces": WorkspacesConfig(
                    default="alpha",
                    items={
                        "alpha": WorkspaceEntry(path=str(ws_alpha), description="Alpha workspace"),
                        "beta": WorkspaceEntry(path=str(ws_beta), description="Beta workspace"),
                    },
                ),
            }
        )

        # Seed a SQLite-only group and speaker names
        state_store.record_group_message(
            message_id="om_spk_1",
            chat_id="oc_alpha",
            sender_open_id="ou_alice",
            sender_name="Alice Chen",
            content="hi",
            created_at_ms=1700000001000,
        )
        state_store.record_group_message(
            message_id="om_spk_2",
            chat_id="oc_alpha",
            sender_open_id="ou_bob",
            sender_name="Bob Li",
            content="yo",
            created_at_ms=1700000002000,
        )
        state_store.record_group_message(
            message_id="om_only_db",
            chat_id="oc_from_db",
            sender_open_id="ou_carol",
            sender_name="Carol",
            content="db group",
            created_at_ms=1700000003000,
        )

        class _FakeClient:
            def list_bot_chats(self) -> list[dict[str, Any]]:
                return [
                    {
                        "chat_id": "oc_live_api",
                        "name": "Product Launch",
                        "description": "Launch coordination",
                        "chat_mode": "group",
                        "owner_id": "ou_super_admin",
                    }
                ]

        docs = _ScopeFakeDocsService(settings, client=_FakeClient())
        server = create_mcp_server(settings, docs_service=docs, store=state_store)

        p2p_admin_turn = state_store.create_active_turn(
            chat_id="oc_p2p_admin",
            requester_open_id="ou_super_admin",
            workspace_name="alpha",
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="p2p",
        )
        grp_admin_turn = state_store.create_active_turn(
            chat_id="oc_alpha",
            requester_open_id="ou_super_admin",
            workspace_name="alpha",
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="group",
            file_scope="workspace_ro",
            allowed_paths=[str(ws_alpha)],
        )
        legacy_grp_turn = state_store.create_active_turn(
            chat_id="oc_alpha",
            requester_open_id="ou_super_admin",
            workspace_name="alpha",
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="",
        )
        p2p_non_admin_turn = state_store.create_active_turn(
            chat_id="oc_p2p_guest",
            requester_open_id="ou_guest",
            workspace_name="alpha",
            doc_alias="diary",
            role="trusted_member",
            permissions=build_effective_permissions("trusted_member"),
            chat_type="p2p",
        )

        async with Client(server) as client:
            # --- 1. list_managed_groups merges API + YAML + SQLite ---
            listed = _extract_json(
                await client.call_tool(
                    "list_managed_groups",
                    {"turn_token": p2p_admin_turn.turn_token},
                )
            )
            group_ids = {g["chat_id"] for g in listed["groups"]}
            assert {"oc_alpha", "oc_dup_1", "oc_dup_2", "oc_from_db", "oc_live_api"} <= group_ids
            alpha_row = next(g for g in listed["groups"] if g["chat_id"] == "oc_alpha")
            assert alpha_row["name"] == "Alpha Team"
            assert alpha_row["cached_messages_count"] == 2
            assert alpha_row["file_scope"] == "unrestricted"
            assert alpha_row["default_member_can_use_local_files"] is False

            # Non-admin denied on list_managed_groups & get_group_policy
            for ro_tool, ro_args in (
                ("list_managed_groups", {"turn_token": p2p_non_admin_turn.turn_token}),
                ("get_group_policy", {"chat_id_or_name": "Alpha Team", "turn_token": p2p_non_admin_turn.turn_token}),
            ):
                res = await client.call_tool(ro_tool, ro_args)
                assert res.is_error is True
                assert "Permission denied" in res.content[0].text

            # --- 2. get_group_policy resolves by name & detects ambiguity ---
            got = _extract_json(
                await client.call_tool(
                    "get_group_policy",
                    {"chat_id_or_name": "alpha team", "turn_token": p2p_admin_turn.turn_token},
                )
            )
            assert got["status"] == "ok"
            assert got["group"]["chat_id"] == "oc_alpha"
            assert any(m["open_id"] == "ou_alice" and m["display_name"] == "Alice Chen" for m in got["members"])

            ambig = _extract_json(
                await client.call_tool(
                    "get_group_policy",
                    {"chat_id_or_name": "Sync Room", "turn_token": p2p_admin_turn.turn_token},
                )
            )
            assert ambig["status"] == "ambiguous"
            assert {c["chat_id"] for c in ambig["candidates"]} == {"oc_dup_1", "oc_dup_2"}

            # --- 3. CRITICAL SECURITY: update_group_policy & update_group_member_role blocked on group/empty/forged/non-admin ---
            for bad_token in (
                grp_admin_turn.turn_token,
                legacy_grp_turn.turn_token,
                p2p_non_admin_turn.turn_token,
                "",
                "turn_forged_xyz",
            ):
                res_pol = await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "file_scope": "unrestricted",
                        "turn_token": bad_token,
                    },
                )
                assert res_pol.is_error is True, f"update_group_policy should reject token={bad_token!r}"

                res_mem = await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "member_open_id_or_name": "ou_alice",
                        "role": "admin",
                        "turn_token": bad_token,
                    },
                )
                assert res_mem.is_error is True, f"update_group_member_role should reject token={bad_token!r}"

            # Zero DB mutations from all rejected attempts!
            assert state_store.get_group_policy_override("oc_alpha") == {}

            # --- 4. P2P admin updates group policy cleanly ---
            upd = _extract_json(
                await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "Product Launch",
                        "file_scope": "workspace_ro",
                        "workspace": "beta",
                        "allowed_paths": [str(custom_dir)],
                        "enforce_scope_for_admins": True,
                        "allow_all_members": True,
                        "default_member_role": "member",
                        "default_member_can_use_local_files": True,
                        "context_enabled": True,
                        "context_max_messages": 60,
                        "session_scope": "chat",
                        "require_mention": True,
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert upd["status"] == "ok"
            assert upd["chat_id"] == "oc_live_api"
            assert upd["group"]["file_scope"] == "workspace_ro"
            assert upd["group"]["workspace"] == "beta"
            assert upd["group"]["allowed_paths"] == [str(custom_dir.resolve())]
            assert upd["group"]["enforce_scope_for_admins"] is True
            assert upd["group"]["default_member_can_use_local_files"] is True
            assert upd["group"]["session_scope"] == "chat"

            # Verify persisted in SQLite & audit log written
            saved = state_store.get_group_policy_override("oc_live_api")
            assert saved["file_scope"] == "workspace_ro"
            assert saved["allowed_paths"] == [str(custom_dir.resolve())]
            assert saved["default_member_overrides"]["can_use_local_files"] is True
            logs = state_store.list_recent_audit_logs(limit=20, chat_id="oc_live_api")
            assert any(log.action == "mcp_update_group_policy" and log.status == "ok" for log in logs)

            # Clearing allowed_paths=[] falls back to bound workspace (beta)
            cleared = _extract_json(
                await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "oc_live_api",
                        "allowed_paths": [],
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert cleared["group"]["allowed_paths"] == []
            assert cleared["effective_allowed_dirs"] == [str(ws_beta.resolve())]

            # Validation rejects bad workspace, bad file_scope, sensitive/missing/file allowed_paths
            for bad_kwargs in (
                {"file_scope": "godmode"},
                {"workspace": "nonexistent_ws"},
                {"allowed_paths": ["/"]},
                {"allowed_paths": ["~/.ssh"]},
                {"allowed_paths": [str(tmp_path / "missing_dir")]},
                {"allowed_paths": [str(not_a_dir)]},
                {"default_member_role": "superuser"},
                {"session_scope": "invalid"},
            ):
                bad_res = await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "turn_token": p2p_admin_turn.turn_token,
                        **bad_kwargs,
                    },
                )
                assert bad_res.is_error is True, f"Expected validation error for {bad_kwargs}"

            # --- 5. update_group_member_role from P2P admin ---
            # Resolve member by case-insensitive display name ("alice chen")
            m_upd = _extract_json(
                await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "Alpha Team",
                        "member_open_id_or_name": "alice chen",
                        "role": "readonly",
                        "grant_capabilities": ["files"],
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert m_upd["status"] == "ok"
            assert m_upd["member_open_id"] == "ou_alice"
            assert m_upd["effective_permissions"]["role"] == "readonly"
            assert m_upd["effective_permissions"]["can_access_feishu_docs"] is True
            assert m_upd["effective_permissions"]["can_use_local_files"] is True

            # Block & unblock Bob
            b_blk = _extract_json(
                await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "member_open_id_or_name": "Bob Li",
                        "blocked": True,
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert b_blk["is_blocked"] is True
            assert b_blk["effective_permissions"] is None

            b_unblk = _extract_json(
                await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "member_open_id_or_name": "ou_bob",
                        "blocked": False,
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert b_unblk["is_blocked"] is False
            assert b_unblk["effective_permissions"]["role"] == "member"

            # Global super-admin is protected from demotion or blocking!
            sa_res = await client.call_tool(
                "update_group_member_role",
                {
                    "chat_id_or_name": "oc_alpha",
                    "member_open_id_or_name": "ou_super_admin",
                    "role": "member",
                    "blocked": True,
                    "turn_token": p2p_admin_turn.turn_token,
                },
            )
            assert sa_res.is_error is True
            assert "global super-admin" in sa_res.content[0].text

            # clear_override resets Alice back to group default
            m_clr = _extract_json(
                await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": "oc_alpha",
                        "member_open_id_or_name": "ou_alice",
                        "clear_override": True,
                        "turn_token": p2p_admin_turn.turn_token,
                    },
                )
            )
            assert m_clr["status"] == "ok"
            assert m_clr["effective_permissions"]["role"] == "member"
            assert m_clr["effective_permissions"]["can_use_local_files"] is False

    async def test_local_conversations_blocked_under_file_scope_but_allowed_in_p2p(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        ws_dir = tmp_path / "ws_scoped"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "workspaces": WorkspacesConfig(
                    default="scoped",
                    items={"scoped": WorkspaceEntry(path=str(ws_dir))},
                )
            }
        )

        class _FakeConvs:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def list_conversations(self, **kwargs: Any) -> list[Any]:
                self.calls.append("list")
                return []

            def read_conversation(self, *args: Any, **kwargs: Any) -> Any:
                self.calls.append("read")
                return SimpleNamespace(model_dump=lambda mode="json": {"conversation_id": "c1", "turns": []})

            def _require_send_enabled(self) -> None:
                return None

            def resolve_conversation(self, target: str) -> Any:
                return SimpleNamespace(conversation_id="conv_target_1", title="Target")

            async def send_to_conversation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls.append("send")
                return {"conversation_id": "conv_target_1", "status": "ok"}

        fake_convs = _FakeConvs()
        docs = _ScopeFakeDocsService(settings)
        server = create_mcp_server(
            settings,
            docs_service=docs,
            store=state_store,
            conversations_service=fake_convs,  # type: ignore[arg-type]
        )

        admin_perms = build_effective_permissions("admin")
        p2p_admin = state_store.create_active_turn(
            chat_id="oc_p2p_admin",
            requester_open_id="ou_test_admin",
            workspace_name="scoped",
            doc_alias="diary",
            role="admin",
            permissions=admin_perms,
            chat_type="p2p",
        )
        restricted_turns = [
            state_store.create_active_turn(
                chat_id=f"oc_grp_{scope}",
                requester_open_id="ou_test_admin",
                workspace_name="scoped",
                doc_alias="diary",
                role="admin",
                permissions=admin_perms,
                chat_type="group",
                file_scope=scope,
                allowed_paths=[str(ws_dir)],
            )
            for scope in ("none", "workspace_ro", "workspace_rw")
        ]

        async with Client(server) as client:
            for turn in restricted_turns:
                for tool_name, args in (
                    ("list_local_conversations", {"turn_token": turn.turn_token}),
                    (
                        "read_local_conversation",
                        {"conversation_id": "conv_target_1", "turn_token": turn.turn_token},
                    ),
                    (
                        "send_to_local_conversation",
                        {
                            "conversation_id": "conv_target_1",
                            "message": "escalate",
                            "turn_token": turn.turn_token,
                        },
                    ),
                ):
                    res = await client.call_tool(tool_name, args)
                    assert res.is_error is True, f"{tool_name} must be denied in {turn.file_scope}"
                    assert "Permission denied" in res.content[0].text
                    assert "local conversation" in res.content[0].text

            # Zero invocations reached LocalConversationsService during restricted turns!
            assert fake_convs.calls == []

            # Audit log captured denials
            logs = state_store.list_recent_audit_logs(limit=20)
            assert any(
                log.action == "send_to_local_conversation"
                and log.status == "denied"
                and "local_conversations_blocked" in str(log.detail.get("reason", ""))
                for log in logs
            )

            # P2P admin turn still succeeds cleanly!
            ok_list = _extract_json(
                await client.call_tool(
                    "list_local_conversations",
                    {"turn_token": p2p_admin.turn_token},
                )
            )
            assert ok_list["count"] == 0
            ok_read = _extract_json(
                await client.call_tool(
                    "read_local_conversation",
                    {"conversation_id": "conv_target_1", "turn_token": p2p_admin.turn_token},
                )
            )
            assert ok_read["conversation_id"] == "c1"
            assert fake_convs.calls == ["list", "read"]

    async def test_fail_closed_empty_chat_type_and_non_global_target_group_admin_isolation(
        self,
        test_settings: Settings,
        tmp_path: Path,
        state_store: StateStore,
    ) -> None:
        ws_dir = tmp_path / "ws_iso"
        ws_dir.mkdir()
        settings = test_settings.model_copy(
            update={
                "feishu": FeishuConfig(
                    allowed_open_ids=["ou_super_admin"],
                    members={
                        # Non-global user who has P2P admin capability in global member table,
                        # is admin in Group A, and is explicitly ONLY a member (or blocked) in Group B.
                        "ou_scoped_admin": MemberConfig(
                            role="admin",
                            display_name="Scoped Admin",
                        ),
                    },
                    groups={
                        "oc_group_a": GroupPolicyConfig(
                            name="Team Alpha",
                            admins=["ou_scoped_admin"],
                            allow_all_members=True,
                        ),
                        "oc_group_b": GroupPolicyConfig(
                            name="Team Beta",
                            members={"ou_scoped_admin": MemberConfig(role="member")},
                            allow_all_members=True,
                        ),
                        "oc_group_blocked": GroupPolicyConfig(
                            name="Team Secret",
                            blocked_open_ids=["ou_scoped_admin"],
                        ),
                        "oc_dup_a": GroupPolicyConfig(
                            name="Shared Name",
                            admins=["ou_scoped_admin"],
                        ),
                        "oc_dup_b": GroupPolicyConfig(
                            name="Shared Name",
                            members={"ou_scoped_admin": MemberConfig(role="readonly")},
                        ),
                    },
                ),
                "workspaces": WorkspacesConfig(
                    default="iso",
                    items={"iso": WorkspaceEntry(path=str(ws_dir))},
                ),
            }
        )
        docs = _ScopeFakeDocsService(settings)
        server = create_mcp_server(settings, docs_service=docs, store=state_store)

        # Unlisted/brand-new group with 0 cached messages, no SQLite override, and empty chat_type=""
        unlisted_empty_ct_turn = state_store.create_active_turn(
            chat_id="oc_brand_new_unlisted_group",
            requester_open_id="ou_super_admin",
            workspace_name="iso",
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="",
        )

        # Non-global scoped admin in P2P
        scoped_p2p_turn = state_store.create_active_turn(
            chat_id="oc_p2p_scoped",
            requester_open_id="ou_scoped_admin",
            workspace_name="iso",
            doc_alias="diary",
            role="admin",
            permissions=build_effective_permissions("admin"),
            chat_type="p2p",
        )

        async with Client(server) as client:
            # 1. Fail-closed: empty chat_type="" on an unlisted group MUST be rejected on mutations!
            res_unlisted_pol = await client.call_tool(
                "update_group_policy",
                {
                    "chat_id_or_name": "oc_group_a",
                    "file_scope": "unrestricted",
                    "turn_token": unlisted_empty_ct_turn.turn_token,
                },
            )
            assert res_unlisted_pol.is_error is True
            assert "cannot be called from a group turn" in res_unlisted_pol.content[0].text

            res_unlisted_mem = await client.call_tool(
                "update_group_member_role",
                {
                    "chat_id_or_name": "oc_group_a",
                    "member_open_id_or_name": "ou_alice",
                    "role": "admin",
                    "turn_token": unlisted_empty_ct_turn.turn_token,
                },
            )
            assert res_unlisted_mem.is_error is True
            assert "cannot be called from a group turn" in res_unlisted_mem.content[0].text

            # 2. list_managed_groups for non-global admin ONLY returns groups they admin (Group A & oc_dup_a)!
            listed = _extract_json(
                await client.call_tool(
                    "list_managed_groups",
                    {"turn_token": scoped_p2p_turn.turn_token},
                )
            )
            visible_ids = {g["chat_id"] for g in listed["groups"]}
            assert visible_ids == {"oc_group_a", "oc_dup_a"}
            assert "oc_group_b" not in visible_ids
            assert "oc_group_blocked" not in visible_ids
            assert "oc_dup_b" not in visible_ids

            # 3. get_group_policy succeeds for Group A, DENIED for Group B & Team Secret (by ID and by name)
            ok_a = _extract_json(
                await client.call_tool(
                    "get_group_policy",
                    {"chat_id_or_name": "oc_group_a", "turn_token": scoped_p2p_turn.turn_token},
                )
            )
            assert ok_a["group"]["chat_id"] == "oc_group_a"

            # Duplicate name "Shared Name" resolves cleanly to oc_dup_a without leaking oc_dup_b!
            ok_shared = _extract_json(
                await client.call_tool(
                    "get_group_policy",
                    {"chat_id_or_name": "Shared Name", "turn_token": scoped_p2p_turn.turn_token},
                )
            )
            assert ok_shared["group"]["chat_id"] == "oc_dup_a"

            for forbidden_target in ("oc_group_b", "Team Beta", "oc_group_blocked", "Team Secret"):
                res_get = await client.call_tool(
                    "get_group_policy",
                    {"chat_id_or_name": forbidden_target, "turn_token": scoped_p2p_turn.turn_token},
                )
                assert res_get.is_error is True, f"get_group_policy should deny {forbidden_target}"
                assert "Permission denied" in res_get.content[0].text

                res_upd = await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": forbidden_target,
                        "file_scope": "unrestricted",
                        "turn_token": scoped_p2p_turn.turn_token,
                    },
                )
                assert res_upd.is_error is True, f"update_group_policy should deny {forbidden_target}"
                assert "Permission denied" in res_upd.content[0].text

                res_role = await client.call_tool(
                    "update_group_member_role",
                    {
                        "chat_id_or_name": forbidden_target,
                        "member_open_id_or_name": "ou_alice",
                        "role": "admin",
                        "turn_token": scoped_p2p_turn.turn_token,
                    },
                )
                assert res_role.is_error is True, f"update_group_member_role should deny {forbidden_target}"
                assert "Permission denied" in res_role.content[0].text

            # Zero DB mutations on Group B or Team Secret!
            assert state_store.get_group_policy_override("oc_group_b") == {}
            assert state_store.get_group_policy_override("oc_group_blocked") == {}

            # Updating authorized Group A STILL succeeds cleanly!
            ok_upd_a = _extract_json(
                await client.call_tool(
                    "update_group_policy",
                    {
                        "chat_id_or_name": "Team Alpha",
                        "file_scope": "workspace_ro",
                        "turn_token": scoped_p2p_turn.turn_token,
                    },
                )
            )
            assert ok_upd_a["status"] == "ok"
            assert ok_upd_a["group"]["file_scope"] == "workspace_ro"

            # Verify denied audit logs recorded
            logs = state_store.list_recent_audit_logs(limit=30)
            assert any(
                log.actor_open_id == "ou_scoped_admin"
                and log.status == "denied"
                and log.detail.get("reason") == "target_group_admin_denied"
                for log in logs
            )
