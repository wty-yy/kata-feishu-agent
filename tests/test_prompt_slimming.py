"""Unit tests for continuation prompt slimming, context fingerprinting, and compaction detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from feishu_agent.agy.prompt_builder import (
    DEFAULT_FULL_REFRESH_INTERVAL,
    PromptBuilder,
    compute_prompt_context_fingerprint,
    detect_recent_compaction,
    get_transcript_file_size,
    resolve_conversation_transcript_path,
    should_use_compact_prompt,
)
from feishu_agent.config import Settings, build_effective_permissions
from feishu_agent.models import AttachmentRef, EffectiveFileAccess


def _write_transcript_lines(
    app_data_dir: Path,
    conversation_id: str,
    entries: list[dict[str, Any]],
    *,
    filename: str = "transcript.jsonl",
    append: bool = False,
) -> Path:
    logs_dir = app_data_dir / "brain" / conversation_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / filename
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        for entry in entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return path


class TestCompactTurnPrompt:
    def test_compact_prompt_dramatically_shrinks_continuation_and_keeps_dynamic_essentials(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Configure a fake imapmail setup to ensure full prompt includes it and compact omits it
        cfg_file = tmp_path / "accounts.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "accounts": {
                        "work": {
                            "email": "user@example.com",
                            "password": "secret",
                            "host": "imap.example.com",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        fake_bin = tmp_path / "imapmail"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_bin.chmod(0o755)
        monkeypatch.setenv("IMAPMAIL_CONFIG", str(cfg_file))
        monkeypatch.setattr("feishu_agent.agy.prompt_builder.shutil.which", lambda _n: str(fake_bin))

        unrestricted = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={"sandbox": False, "allow_all_local_files": True}
                )
            }
        )
        builder = PromptBuilder(unrestricted)
        configured_docs = [
            {
                "alias": "diary",
                "target": "https://example.feishu.cn/docx/doxcnDiary123",
                "description": "Personal diary",
            },
            {
                "alias": "weekly",
                "target": "https://example.feishu.cn/wiki/wikcnWeekly456",
                "description": "Weekly wiki",
            },
        ]

        common_kwargs: dict[str, Any] = {
            "user_text": "/status check build",
            "chat_id": "oc_chat_p2p",
            "requester_open_id": "ou_admin_1",
            "workspace_name": "demo",
            "workspace_path": tmp_workspace,
            "doc_alias": "diary",
            "doc_target": "https://example.feishu.cn/docx/doxcnDiary123",
            "turn_token": "turn_tok_fresh_002",
            "attachments": [],
            "configured_docs": configured_docs,
            "is_group": False,
            "agy_account": "acct-main",
            "is_p2p_admin": True,
        }

        full_prompt = builder.build_turn_prompt(**common_kwargs)
        compact_prompt = builder.build_turn_prompt(**common_kwargs, compact=True)

        # Significant size savings (full > 8KB, compact < 900 chars)
        assert len(full_prompt) > 8000
        assert len(compact_prompt) < 900
        assert len(compact_prompt) < len(full_prompt) * 0.15

        # Never starts with '/' even when user_text begins with a slash command
        assert not compact_prompt.startswith("/")

        # Dynamic essentials preserved
        assert "feishu-docs" in compact_prompt
        assert "## Active Turn Context" in compact_prompt
        assert "`oc_chat_p2p` (p2p)" in compact_prompt
        assert "`ou_admin_1`" in compact_prompt
        assert "- Active Agy Account: `acct-main`" in compact_prompt
        assert f"- Working Directory: `demo` (`{tmp_workspace}`)" in compact_prompt
        assert "- Default Feishu Doc Alias: `diary` (`https://example.feishu.cn/docx/doxcnDiary123`)" in compact_prompt
        assert "- Turn Token: `turn_tok_fresh_002`" in compact_prompt
        assert "SECURITY BOUNDARY:" in compact_prompt
        assert "<<<BEGIN_USER_REQUEST>>>\n/status check build\n<<<END_USER_REQUEST>>>" in compact_prompt

        # Static tool manuals & static doc list omitted
        assert "## Configured Feishu Document Aliases" not in compact_prompt
        assert "wikcnWeekly456" not in compact_prompt
        assert "propose_replace_block" not in compact_prompt
        assert "start_feishu_swarm" not in compact_prompt
        assert "start_feishu_goal" not in compact_prompt
        assert "schedule_feishu_alarm" not in compact_prompt
        assert "import_file_to_sheet" not in compact_prompt
        assert "send_to_local_conversation" not in compact_prompt
        assert "P2P Admin Cross-Group Control Plane" not in compact_prompt
        assert "Local Multi-Account Email Reading" not in compact_prompt
        assert "imapmail" not in compact_prompt

    def test_compact_prompt_omits_optional_fields_when_unset_and_handles_empty_text(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        builder = PromptBuilder(test_settings)
        prompt = builder.build_turn_prompt(
            user_text="   ",
            chat_id="oc_min",
            requester_open_id="ou_1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="",
            doc_target=None,
            turn_token="tok_min",
            attachments=[],
            configured_docs=[],
            is_group=False,
            compact=True,
        )
        assert "Current Speaker:" not in prompt
        assert "Member Role:" not in prompt
        assert "Active Agy Account:" not in prompt
        assert "Default Feishu Doc Alias:" not in prompt
        assert "Attached Files" not in prompt
        assert "<group_chat_context>" not in prompt
        assert "(No text provided; refer to the attached files above.)" in prompt
        # Lean header stays well within target budget
        header = prompt.split("## User Request", 1)[0]
        assert 250 <= len(header) <= 550

    def test_compact_prompt_always_preserves_file_access_policy_and_member_rbac(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        unrestricted_settings = test_settings.model_copy(
            update={
                "agy": test_settings.agy.model_copy(
                    update={"sandbox": False, "allow_all_local_files": True}
                )
            }
        )
        builder = PromptBuilder(unrestricted_settings)
        member_perms = build_effective_permissions("member", display_name="Alice")
        file_access = EffectiveFileAccess(
            scope="workspace_ro",
            allowed_dirs=[str(tmp_workspace)],
            primary_workspace=str(tmp_workspace),
            can_read_files=True,
            can_write_files=False,
            can_run_commands=False,
            restrict_to_allowed_dirs=True,
            is_group_turn=True,
            enforced_by_group=True,
        )

        prompt = builder.build_turn_prompt(
            user_text="看一下 README",
            chat_id="oc_group_sec",
            requester_open_id="ou_alice",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="secret_doc",
            doc_target="https://example.feishu.cn/docx/doxcnSecret999",
            turn_token="tok_sec_1",
            attachments=[],
            configured_docs=[
                {"alias": "secret_doc", "target": "doxcnSecret999", "description": "private"}
            ],
            is_group=True,
            speaker_name="Alice",
            group_context="[10:01] Bob: 请帮我看 README",
            permissions=member_perms,
            file_access=file_access,
            compact=True,
        )

        # Security boundaries MUST ALWAYS stay in compact mode
        assert "- Current Speaker: `Alice`" in prompt
        assert "- Member Role: `member`" in prompt
        assert "Member RBAC Boundary (enforced at CLI & MCP layers)" in prompt
        assert "<file_access_policy>" in prompt
        assert "</file_access_policy>" in prompt
        assert "Effective File Scope: `workspace_ro`" in prompt
        assert "STRICT RULE (READ-ONLY)" in prompt
        assert "GROUP CONTROL-PLANE LOCK" in prompt
        assert "SECURITY BOUNDARY:" in prompt

        # Group context & speaker header preserved
        assert "<group_chat_context>" in prompt
        assert "[10:01] Bob: 请帮我看 README" in prompt
        assert "## User Request (from Alice)" in prompt

        # Never leak denied doc target or admin-only capabilities
        assert "doxcnSecret999" not in prompt
        assert "full-host local file debugging" not in prompt
        assert "imapmail" not in prompt

    def test_compact_prompt_preserves_attachments_and_group_context(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        builder = PromptBuilder(test_settings)
        attachments = [
            AttachmentRef(
                kind="image",
                file_key="img_1",
                file_name="diagram.png",
                local_path="/tmp/media/diagram.png",
                mime_type="image/png",
                size_bytes=4096,
            ),
            AttachmentRef(
                kind="file",
                file_key="file_2",
                file_name="report.pdf",
                local_path="/tmp/media/report.pdf",
            ),
        ]

        prompt = builder.build_turn_prompt(
            user_text="分析附件",
            chat_id="oc_grp_att",
            requester_open_id="ou_u1",
            workspace_name="demo",
            workspace_path=tmp_workspace,
            doc_alias="diary",
            doc_target=None,
            turn_token="tok_att_1",
            attachments=attachments,
            configured_docs=[],
            is_group=True,
            speaker_name="Bob",
            group_context="[12:00] Carol: 我发了图",
            compact=True,
        )

        assert "## Attached Files From User Message (Downloaded Locally)" in prompt
        assert "`diagram.png` (image, image/png, 4096 bytes) -> `/tmp/media/diagram.png`" in prompt
        assert "`report.pdf` (file) -> `/tmp/media/report.pdf`" in prompt
        assert "<group_chat_context>\n[12:00] Carol: 我发了图\n</group_chat_context>" in prompt
        assert "## User Request (from Bob)" in prompt


class TestContextFingerprint:
    def _base_kwargs(self, tmp_workspace: Path) -> dict[str, Any]:
        return {
            "chat_id": "oc_chat_1",
            "is_group": False,
            "workspace_name": "demo",
            "workspace_path": tmp_workspace,
            "doc_alias": "diary",
            "doc_target": "https://example.feishu.cn/docx/abc",
            "agy_account": "acct-a",
            "configured_docs": [
                {"alias": "diary", "target": "doxcn1", "description": "Diary"},
                {"alias": "wiki", "target": "wikcn2", "description": "Wiki"},
            ],
            "permissions": build_effective_permissions("admin", display_name="Owner"),
            "file_access": EffectiveFileAccess(
                scope="unrestricted",
                allowed_dirs=[str(tmp_workspace)],
                primary_workspace=str(tmp_workspace),
                can_read_files=True,
                can_write_files=True,
                can_run_commands=True,
                restrict_to_allowed_dirs=False,
                is_group_turn=False,
                enforced_by_group=False,
            ),
            "is_p2p_admin": True,
        }

    def test_fingerprint_is_deterministic_and_order_invariant(self, tmp_workspace: Path) -> None:
        base = self._base_kwargs(tmp_workspace)
        fp1 = compute_prompt_context_fingerprint(**base)
        assert len(fp1) == 64  # SHA-256 hex digest

        # Reordered configured_docs, str workspace_path, different display_name -> identical
        variant = dict(base)
        variant["workspace_path"] = str(tmp_workspace)
        variant["configured_docs"] = list(reversed(base["configured_docs"]))
        variant["permissions"] = build_effective_permissions("admin", display_name="Different Name")
        fp2 = compute_prompt_context_fingerprint(**variant)
        assert fp1 == fp2

    @pytest.mark.parametrize(
        ("field", "new_value"),
        [
            ("chat_id", "oc_chat_2"),
            ("is_group", True),
            ("workspace_name", "other_ws"),
            ("workspace_path", Path("/tmp/other_workspace")),
            ("doc_alias", "weekly"),
            ("doc_target", "https://example.feishu.cn/docx/xyz"),
            ("agy_account", "acct-b"),
            ("configured_docs", [{"alias": "diary", "target": "doxcn1", "description": "Changed"}]),
            ("permissions", build_effective_permissions("member")),
            (
                "permissions",
                build_effective_permissions("trusted_member").model_copy(
                    update={"can_write_feishu_docs": True}
                ),
            ),
            ("permissions", None),
            (
                "file_access",
                EffectiveFileAccess(
                    scope="workspace_ro",
                    allowed_dirs=["/tmp/ro"],
                    primary_workspace="/tmp/ro",
                    can_read_files=True,
                    can_write_files=False,
                    can_run_commands=False,
                    restrict_to_allowed_dirs=True,
                    is_group_turn=True,
                    enforced_by_group=True,
                ),
            ),
            ("file_access", None),
            ("is_p2p_admin", False),
        ],
    )
    def test_fingerprint_changes_on_every_context_mutation(
        self,
        tmp_workspace: Path,
        field: str,
        new_value: Any,
    ) -> None:
        base = self._base_kwargs(tmp_workspace)
        fp_before = compute_prompt_context_fingerprint(**base)
        mutated = dict(base)
        mutated[field] = new_value
        fp_after = compute_prompt_context_fingerprint(**mutated)
        assert fp_before != fp_after

    def test_prompt_builder_compute_context_fingerprint_tracks_settings_changes(
        self,
        tmp_workspace: Path,
        test_settings: Settings,
    ) -> None:
        base = self._base_kwargs(tmp_workspace)
        pb1 = PromptBuilder(test_settings)
        fp1 = pb1.compute_context_fingerprint(**base)

        modified_settings = test_settings.model_copy(
            update={
                "docs": test_settings.docs.model_copy(
                    update={"restrict_writes_to_configured": not test_settings.docs.restrict_writes_to_configured}
                )
            }
        )
        pb2 = PromptBuilder(modified_settings)
        fp2 = pb2.compute_context_fingerprint(**base)
        assert fp1 != fp2


class TestDetectRecentCompaction:
    def test_returns_false_for_missing_or_unsafe_conversation_ids(self, tmp_path: Path) -> None:
        assert detect_recent_compaction("", [tmp_path]) is False
        assert detect_recent_compaction("../escape", [tmp_path]) is False
        assert detect_recent_compaction("a/b", [tmp_path]) is False
        assert detect_recent_compaction("conv_missing", [tmp_path]) is False
        assert detect_recent_compaction("conv_1", []) is False
        assert resolve_conversation_transcript_path("..", [tmp_path]) is None
        assert get_transcript_file_size("conv_missing", [tmp_path]) is None

    def test_detects_real_antigravity_checkpoint_and_respects_timestamp_and_step(
        self,
        tmp_path: Path,
    ) -> None:
        cid = "conv-checkpoint-01"
        _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": 1,
                    "source": "USER",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-23T08:00:00Z",
                    "content": "hello",
                },
                {
                    "step_index": 140,
                    "source": "SYSTEM",
                    "type": "CHECKPOINT",
                    "status": "DONE",
                    "created_at": "2026-12-23T08:10:23Z",
                    "content": "# Resuming from a compaction\n\nYou are continuing work...",
                },
                {
                    "step_index": 141,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-23T08:10:30Z",
                    "content": "Continuing...",
                },
            ],
        )

        # Unfiltered detects compaction
        assert detect_recent_compaction(cid, [tmp_path]) is True

        # Timestamp filtering (2026-12-23T08:10:23Z == 1798013423.0)
        checkpoint_epoch = 1798013423.0
        assert detect_recent_compaction(cid, [tmp_path], since_timestamp=checkpoint_epoch - 5.0) is True
        assert detect_recent_compaction(cid, [tmp_path], since_timestamp=checkpoint_epoch) is False
        assert detect_recent_compaction(cid, [tmp_path], since_timestamp=checkpoint_epoch + 10.0) is False

        # Step filtering
        assert detect_recent_compaction(cid, [tmp_path], since_step=139) is True
        assert detect_recent_compaction(cid, [tmp_path], since_step=140) is False
        assert detect_recent_compaction(cid, [tmp_path], since_step=141) is False

    def test_detects_context_summary_and_ignores_tool_user_and_swarm_false_positives(
        self,
        tmp_path: Path,
    ) -> None:
        cid_fp = "conv-false-positives"
        _write_transcript_lines(
            tmp_path,
            cid_fp,
            [
                {
                    "step_index": 0,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "created_at": "2026-12-23T08:00:00Z",
                    "content": (
                        "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n"
                        "<SYSTEM_MESSAGE>\ncheck for <CONTEXT_SUMMARY> or CHECKPOINT\n</SYSTEM_MESSAGE>"
                    ),
                },
                {
                    "step_index": 1,
                    "source": "USER",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-23T08:01:00Z",
                    "content": "Explain <CONTEXT_SUMMARY> and # Resuming from a compaction",
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "created_at": "2026-12-23T08:02:00Z",
                    "content": 'Showing prompt_builder.py: if "<CONTEXT_SUMMARY>" in content or "CHECKPOINT"',
                },
                {
                    "step_index": 3,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-23T08:03:00Z",
                    "content": "CHECKPOINT and <CONTEXT_SUMMARY> are compaction markers.",
                },
            ],
        )
        assert detect_recent_compaction(cid_fp, [tmp_path]) is False

        # Actual <CONTEXT_SUMMARY> system message DOES trigger
        cid_cs = "conv-context-summary"
        _write_transcript_lines(
            tmp_path,
            cid_cs,
            [
                {
                    "step_index": 10,
                    "source": "SYSTEM",
                    "type": "SYSTEM_MESSAGE",
                    "created_at": "2026-12-23T08:05:00Z",
                    "content": "<CONTEXT_SUMMARY>\nCondensed prior turns.\n</CONTEXT_SUMMARY>",
                }
            ],
            filename="transcript_full.jsonl",
        )
        assert detect_recent_compaction(cid_cs, [str(tmp_path)]) is True

    def test_byte_offset_tracking_and_bounded_tail_seek(self, tmp_path: Path) -> None:
        cid = "conv-offset-tail"
        tpath = _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": 1,
                    "source": "SYSTEM",
                    "type": "CHECKPOINT",
                    "created_at": "2026-12-23T08:00:00Z",
                    "content": "# Resuming from a compaction\nold checkpoint",
                }
            ],
        )
        offset_after_old = get_transcript_file_size(cid, [tmp_path])
        assert offset_after_old is not None and offset_after_old > 0

        # No new bytes written -> O(1) stat fast-path False
        assert detect_recent_compaction(cid, [tmp_path], since_byte_offset=offset_after_old) is False

        # Append normal turns (large padding > 64KB) -> still False
        pad = "x" * 1024
        _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": i,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-23T08:01:00Z",
                    "content": pad,
                }
                for i in range(2, 80)
            ],
            append=True,
        )
        assert detect_recent_compaction(cid, [tmp_path], since_byte_offset=offset_after_old) is False
        # Bounded tail seek with small max_tail_bytes ignores the ancient step-1 checkpoint
        assert detect_recent_compaction(cid, [tmp_path], max_tail_bytes=8192) is False

        offset_before_new_compaction = get_transcript_file_size(cid, [tmp_path])
        assert offset_before_new_compaction is not None

        # Append a fresh CHECKPOINT at the tail -> True!
        _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": 80,
                    "source": "SYSTEM",
                    "type": "CHECKPOINT",
                    "created_at": "2026-12-23T08:15:00Z",
                    "content": "# Resuming from a compaction\nfresh checkpoint",
                }
            ],
            append=True,
        )
        assert (
            detect_recent_compaction(
                cid,
                [tmp_path],
                since_byte_offset=offset_before_new_compaction,
                max_tail_bytes=8192,
            )
            is True
        )
        # Mid-line byte offset before the fresh checkpoint still finds it cleanly
        assert (
            detect_recent_compaction(
                cid,
                [tmp_path],
                since_byte_offset=offset_before_new_compaction - 17,
            )
            is True
        )

        # Fast mtime short-circuit when file mtime is strictly older than since_timestamp
        old_mtime = 1700000000.0
        os.utime(tpath, (old_mtime, old_mtime))
        assert detect_recent_compaction(cid, [tmp_path], since_timestamp=old_mtime + 60.0) is False


class TestShouldUseCompactPrompt:
    def test_all_decision_branches_and_reason_codes(self, tmp_path: Path) -> None:
        fp = "a" * 64

        assert should_use_compact_prompt(
            enabled=False,
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
        ) == (False, "disabled")

        assert should_use_compact_prompt(
            conversation_id=None,
            current_fingerprint=fp,
            last_full_fingerprint=fp,
        ) == (False, "no_conversation_id")

        assert should_use_compact_prompt(
            conversation_id="conv_2",
            last_full_conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
        ) == (False, "conversation_changed")

        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=None,
        ) == (False, "no_prior_full_prompt")

        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint="b" * 64,
        ) == (False, "context_changed")

        # Default refresh interval boundary (25)
        assert DEFAULT_FULL_REFRESH_INTERVAL == 25
        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=24,
        ) == (True, "compact_eligible")

        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=25,
        ) == (False, "refresh_interval_reached")

        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=0,
            full_refresh_interval=0,
        ) == (False, "refresh_interval_reached")

        assert should_use_compact_prompt(
            conversation_id="conv_1",
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=3,
            compaction_detected=True,
        ) == (False, "compaction_detected")

        # End-to-end transcript compaction check via app_data_dirs
        cid = "conv-e2e-compact"
        _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": 1,
                    "source": "USER",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-23T09:00:00Z",
                    "content": "turn 1",
                }
            ],
        )
        offset_t1 = get_transcript_file_size(cid, [tmp_path])
        assert should_use_compact_prompt(
            conversation_id=cid,
            last_full_conversation_id=cid,
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=1,
            app_data_dirs=[tmp_path],
            last_full_byte_offset=offset_t1,
        ) == (True, "compact_eligible")

        # Now agy compacts the conversation
        _write_transcript_lines(
            tmp_path,
            cid,
            [
                {
                    "step_index": 50,
                    "source": "SYSTEM",
                    "type": "CHECKPOINT",
                    "created_at": "2026-12-23T09:30:00Z",
                    "content": "# Resuming from a compaction\nsummary",
                }
            ],
            append=True,
        )
        assert should_use_compact_prompt(
            conversation_id=cid,
            last_full_conversation_id=cid,
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=2,
            app_data_dirs=[tmp_path],
            last_full_byte_offset=offset_t1,
        ) == (False, "compaction_detected")

        # After refreshing full prompt and recording new cursor, compact resumes cleanly
        offset_t2 = get_transcript_file_size(cid, [tmp_path])
        assert should_use_compact_prompt(
            conversation_id=cid,
            last_full_conversation_id=cid,
            current_fingerprint=fp,
            last_full_fingerprint=fp,
            turns_since_full=0,
            app_data_dirs=[tmp_path],
            last_full_byte_offset=offset_t2,
        ) == (True, "compact_eligible")
