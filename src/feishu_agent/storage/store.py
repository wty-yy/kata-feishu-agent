"""Thread- and multi-process-safe SQLite store (WAL mode) for sessions, dedup, approvals, and audit logs."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from feishu_agent.models import (
    ActiveTurn,
    ApprovalActionType,
    ApprovalStatus,
    AuditLogEntry,
    ChatSession,
    EffectivePermissions,
    GoalStatus,
    GoalTask,
    GoalTaskKind,
    GroupContextMessage,
    MemberRole,
    PendingApproval,
    UserOAuthToken,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS processed_events (
    event_id TEXT PRIMARY KEY,
    message_id TEXT,
    received_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_processed_events_received_at
    ON processed_events(received_at);

CREATE TABLE IF NOT EXISTS chat_sessions (
    chat_id TEXT PRIMARY KEY,
    workspace_name TEXT NOT NULL,
    doc_alias TEXT NOT NULL,
    agy_conversation_id TEXT,
    model_override TEXT,
    account_override TEXT,
    auto_approve_mode TEXT,
    topic_title TEXT,
    topic_root_message_id TEXT,
    topic_created_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_agy_conversation_id
    ON chat_sessions(agy_conversation_id);

CREATE TABLE IF NOT EXISTS runtime_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS active_turns (
    turn_token TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    requester_open_id TEXT NOT NULL,
    workspace_name TEXT NOT NULL,
    doc_alias TEXT NOT NULL,
    reply_to_message_id TEXT,
    reply_in_thread INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL DEFAULT 'admin',
    permissions_json TEXT,
    chat_type TEXT NOT NULL DEFAULT '',
    file_scope TEXT NOT NULL DEFAULT '',
    allowed_paths_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_active_turns_expires_at
    ON active_turns(expires_at);

CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    requester_open_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    document_id TEXT NOT NULL,
    doc_label TEXT NOT NULL,
    summary TEXT NOT NULL,
    preview_before TEXT NOT NULL,
    preview_after TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    card_message_id TEXT,
    result_message TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pending_approvals_chat_status
    ON pending_approvals(chat_id, status);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    actor_open_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    status TEXT NOT NULL,
    detail_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp
    ON audit_logs(timestamp);

CREATE TABLE IF NOT EXISTS oauth_tokens (
    account_key TEXT PRIMARY KEY,
    access_token TEXT NOT NULL,
    refresh_token TEXT NOT NULL,
    scope TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    refresh_expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS goal_tasks (
    goal_id TEXT PRIMARY KEY,
    task_kind TEXT NOT NULL DEFAULT 'goal',
    session_key TEXT NOT NULL,
    feishu_chat_id TEXT NOT NULL,
    reply_to_message_id TEXT,
    reply_in_thread INTEGER NOT NULL DEFAULT 0,
    requester_open_id TEXT NOT NULL,
    goal_prompt TEXT NOT NULL,
    status TEXT NOT NULL,
    model_override TEXT,
    interval_seconds INTEGER NOT NULL DEFAULT 900,
    max_iterations INTEGER NOT NULL DEFAULT 0,
    iteration_count INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    next_run_at TEXT NOT NULL,
    last_run_at TEXT,
    last_summary TEXT NOT NULL DEFAULT '',
    last_note TEXT NOT NULL DEFAULT '',
    card_message_id TEXT,
    history_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_goal_tasks_status_next_run
    ON goal_tasks(status, next_run_at);

CREATE INDEX IF NOT EXISTS idx_goal_tasks_session
    ON goal_tasks(session_key, status);

CREATE TABLE IF NOT EXISTS group_messages (
    message_id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL,
    thread_id TEXT NOT NULL DEFAULT '',
    root_id TEXT NOT NULL DEFAULT '',
    parent_id TEXT NOT NULL DEFAULT '',
    sender_open_id TEXT NOT NULL DEFAULT '',
    sender_name TEXT NOT NULL DEFAULT '',
    sender_type TEXT NOT NULL DEFAULT 'user',
    msg_type TEXT NOT NULL DEFAULT 'text',
    content TEXT NOT NULL DEFAULT '',
    created_at_ms INTEGER NOT NULL,
    inserted_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_group_messages_chat_created
    ON group_messages(chat_id, created_at_ms);

CREATE INDEX IF NOT EXISTS idx_group_messages_chat_thread_created
    ON group_messages(chat_id, thread_id, created_at_ms);

CREATE TABLE IF NOT EXISTS group_context_cursors (
    session_key TEXT PRIMARY KEY,
    last_created_at_ms INTEGER NOT NULL DEFAULT 0,
    last_message_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_name_cache (
    open_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_utc(dt: datetime | None = None) -> str:
    return (dt or utc_now()).isoformat()


MAX_GOAL_PHASE_HISTORY = 20


def _trim_phase_history(history: Any) -> list[dict[str, Any]]:
    if not isinstance(history, list):
        return []
    entries = [dict(h) for h in history if isinstance(h, dict)]
    return entries[-MAX_GOAL_PHASE_HISTORY:]


def _decode_phase_history(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return _trim_phase_history(decoded)


class StateStore:
    """SQLite state store safe for concurrent access from the bridge and stdio MCP server."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,  # autocommit; explicit transactions where needed
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(chat_sessions)").fetchall()
        }
        if "auto_approve_mode" not in cols:
            self._conn.execute("ALTER TABLE chat_sessions ADD COLUMN auto_approve_mode TEXT;")
        if "account_override" not in cols:
            self._conn.execute("ALTER TABLE chat_sessions ADD COLUMN account_override TEXT;")
        if "topic_title" not in cols:
            self._conn.execute("ALTER TABLE chat_sessions ADD COLUMN topic_title TEXT;")
        if "topic_root_message_id" not in cols:
            self._conn.execute("ALTER TABLE chat_sessions ADD COLUMN topic_root_message_id TEXT;")
        if "topic_created_at" not in cols:
            self._conn.execute("ALTER TABLE chat_sessions ADD COLUMN topic_created_at TEXT;")

        turn_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(active_turns)").fetchall()
        }
        if "reply_to_message_id" not in turn_cols:
            self._conn.execute("ALTER TABLE active_turns ADD COLUMN reply_to_message_id TEXT;")
        if "reply_in_thread" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE active_turns ADD COLUMN reply_in_thread INTEGER NOT NULL DEFAULT 0;"
            )
        if "role" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE active_turns ADD COLUMN role TEXT NOT NULL DEFAULT 'admin';"
            )
        if "permissions_json" not in turn_cols:
            self._conn.execute("ALTER TABLE active_turns ADD COLUMN permissions_json TEXT;")
        if "chat_type" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE active_turns ADD COLUMN chat_type TEXT NOT NULL DEFAULT '';"
            )
        if "file_scope" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE active_turns ADD COLUMN file_scope TEXT NOT NULL DEFAULT '';"
            )
        if "allowed_paths_json" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE active_turns ADD COLUMN allowed_paths_json TEXT NOT NULL DEFAULT '[]';"
            )

        goal_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(goal_tasks)").fetchall()
        }
        if goal_cols and "task_kind" not in goal_cols:
            self._conn.execute(
                "ALTER TABLE goal_tasks ADD COLUMN task_kind TEXT NOT NULL DEFAULT 'goal';"
            )
        if goal_cols and "card_message_id" not in goal_cols:
            self._conn.execute("ALTER TABLE goal_tasks ADD COLUMN card_message_id TEXT;")
        if goal_cols and "history_json" not in goal_cols:
            self._conn.execute(
                "ALTER TABLE goal_tasks ADD COLUMN history_json TEXT NOT NULL DEFAULT '[]';"
            )
        if goal_cols and "model_override" not in goal_cols:
            self._conn.execute("ALTER TABLE goal_tasks ADD COLUMN model_override TEXT;")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Event Deduplication
    # ------------------------------------------------------------------
    def record_event_if_new(self, event_id: str, message_id: str | None = None) -> bool:
        """Atomically record an event_id; returns True only if it has never been seen before."""
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO processed_events (event_id, message_id, received_at)
                VALUES (?, ?, ?)
                """,
                (event_id, message_id, iso_utc()),
            )
            return cur.rowcount == 1

    def prune_old_events(self, max_age_days: int = 7) -> int:
        cutoff = iso_utc(utc_now() - timedelta(days=max_age_days))
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM processed_events WHERE received_at < ?",
                (cutoff,),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Chat Sessions
    # ------------------------------------------------------------------
    def get_session(self, chat_id: str) -> ChatSession | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chat_sessions WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                return None
            return ChatSession(**dict(row))

    def find_session_by_conversation_id(
        self,
        conversation_id: str,
        *,
        allow_prefix: bool = False,
    ) -> ChatSession | None:
        """Find the Feishu ChatSession bound to `conversation_id` (case-insensitive).

        Prefers an exact match (picking the most recent `updated_at` if multiple rows share it).
        When `allow_prefix=True` and `conversation_id` has >= 6 characters, falls back to an
        unambiguous prefix match (again picking the most recent `updated_at`).
        """
        raw = (conversation_id or "").strip().lower()
        if not raw:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM chat_sessions
                WHERE agy_conversation_id IS NOT NULL
                  AND LOWER(agy_conversation_id) = ?
                ORDER BY updated_at DESC, chat_id DESC
                LIMIT 1
                """,
                (raw,),
            ).fetchone()
            if row is not None:
                return ChatSession(**dict(row))

            if not allow_prefix or len(raw) < 6:
                return None

            escaped = raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            rows = self._conn.execute(
                """
                SELECT * FROM chat_sessions
                WHERE agy_conversation_id IS NOT NULL
                  AND LOWER(agy_conversation_id) LIKE ? ESCAPE '\\'
                ORDER BY updated_at DESC, chat_id DESC
                """,
                (f"{escaped}%",),
            ).fetchall()
            if not rows:
                return None
            distinct_ids = {str(r["agy_conversation_id"]).lower() for r in rows}
            if len(distinct_ids) != 1:
                return None
            return ChatSession(**dict(rows[0]))

    def upsert_session(self, session: ChatSession) -> ChatSession:
        updated = session.model_copy(update={"updated_at": iso_utc()})
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chat_sessions (
                    chat_id, workspace_name, doc_alias, agy_conversation_id,
                    model_override, account_override, auto_approve_mode,
                    topic_title, topic_root_message_id, topic_created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    workspace_name = excluded.workspace_name,
                    doc_alias = excluded.doc_alias,
                    agy_conversation_id = excluded.agy_conversation_id,
                    model_override = excluded.model_override,
                    account_override = excluded.account_override,
                    auto_approve_mode = excluded.auto_approve_mode,
                    topic_title = excluded.topic_title,
                    topic_root_message_id = excluded.topic_root_message_id,
                    topic_created_at = excluded.topic_created_at,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.chat_id,
                    updated.workspace_name,
                    updated.doc_alias,
                    updated.agy_conversation_id,
                    updated.model_override,
                    updated.account_override,
                    updated.auto_approve_mode,
                    updated.topic_title,
                    updated.topic_root_message_id,
                    updated.topic_created_at,
                    updated.updated_at,
                ),
            )
        return updated

    # ------------------------------------------------------------------
    # Runtime Key-Value Settings (e.g. global default agy account)
    # ------------------------------------------------------------------
    def get_runtime_setting(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM runtime_settings WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            return str(row["value"])

    def set_runtime_setting(self, key: str, value: str | None) -> None:
        with self._lock:
            if value is None or value == "":
                self._conn.execute("DELETE FROM runtime_settings WHERE key = ?", (key,))
            else:
                self._conn.execute(
                    """
                    INSERT INTO runtime_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, iso_utc()),
                )

    def clear_session_conversation(self, chat_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE chat_sessions SET agy_conversation_id = NULL, updated_at = ? WHERE chat_id = ?",
                (iso_utc(), chat_id),
            )

    # ------------------------------------------------------------------
    # Active Turn Tokens (anti-spoofing bridge <-> MCP binding)
    # ------------------------------------------------------------------
    def create_active_turn(
        self,
        *,
        chat_id: str,
        requester_open_id: str,
        workspace_name: str,
        doc_alias: str,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        role: MemberRole | None = None,
        permissions: EffectivePermissions | None = None,
        chat_type: str = "",
        file_scope: str = "",
        allowed_paths: Sequence[str] | None = None,
        ttl_seconds: int = 900,
    ) -> ActiveTurn:
        now = utc_now()
        effective_role: MemberRole = (
            role if role is not None else (permissions.role if permissions is not None else "admin")
        )
        clean_allowed = [str(p).strip() for p in (allowed_paths or []) if str(p).strip()]
        turn = ActiveTurn(
            turn_token=f"turn_{secrets.token_hex(12)}",
            chat_id=chat_id,
            requester_open_id=requester_open_id,
            workspace_name=workspace_name,
            doc_alias=doc_alias,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            role=effective_role,
            permissions=permissions,
            chat_type=(chat_type or "").strip(),
            file_scope=(file_scope or "").strip(),
            allowed_paths=clean_allowed,
            created_at=iso_utc(now),
            expires_at=iso_utc(now + timedelta(seconds=ttl_seconds)),
        )
        perms_json = permissions.model_dump_json() if permissions is not None else None
        allowed_paths_json = json.dumps(clean_allowed, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO active_turns (
                    turn_token, chat_id, requester_open_id, workspace_name, doc_alias,
                    reply_to_message_id, reply_in_thread, role, permissions_json,
                    chat_type, file_scope, allowed_paths_json,
                    created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.turn_token,
                    turn.chat_id,
                    turn.requester_open_id,
                    turn.workspace_name,
                    turn.doc_alias,
                    turn.reply_to_message_id,
                    1 if turn.reply_in_thread else 0,
                    turn.role,
                    perms_json,
                    turn.chat_type,
                    turn.file_scope,
                    allowed_paths_json,
                    turn.created_at,
                    turn.expires_at,
                ),
            )
        return turn

    def get_active_turn(self, turn_token: str) -> ActiveTurn | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM active_turns WHERE turn_token = ?",
                (turn_token,),
            ).fetchone()
            if row is None:
                return None
            row_dict = dict(row)
            row_dict["reply_in_thread"] = bool(row_dict.get("reply_in_thread", 0))
            raw_perms = row_dict.pop("permissions_json", None)
            if raw_perms:
                try:
                    row_dict["permissions"] = EffectivePermissions.model_validate_json(raw_perms)
                except Exception:
                    row_dict["permissions"] = None
            else:
                row_dict["permissions"] = None
            raw_allowed = row_dict.pop("allowed_paths_json", None)
            parsed_allowed: list[str] = []
            if raw_allowed:
                try:
                    decoded = json.loads(raw_allowed)
                    if isinstance(decoded, list):
                        parsed_allowed = [str(p).strip() for p in decoded if str(p).strip()]
                except (TypeError, ValueError):
                    parsed_allowed = []
            row_dict["allowed_paths"] = parsed_allowed
            row_dict["chat_type"] = str(row_dict.get("chat_type") or "").strip()
            row_dict["file_scope"] = str(row_dict.get("file_scope") or "").strip()
            if not row_dict.get("role"):
                row_dict["role"] = "admin"
            turn = ActiveTurn(**row_dict)
            if datetime.fromisoformat(turn.expires_at) < utc_now():
                self._conn.execute("DELETE FROM active_turns WHERE turn_token = ?", (turn_token,))
                return None
            return turn

    def delete_active_turn(self, turn_token: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM active_turns WHERE turn_token = ?", (turn_token,))

    # ------------------------------------------------------------------
    # Pending Approvals (Tiered Write Protection)
    # ------------------------------------------------------------------
    def create_pending_approval(
        self,
        *,
        chat_id: str,
        requester_open_id: str,
        action_type: ApprovalActionType,
        document_id: str,
        doc_label: str,
        summary: str,
        preview_before: str,
        preview_after: str,
        payload: dict[str, Any],
        ttl_minutes: int = 30,
    ) -> PendingApproval:
        now = utc_now()
        approval = PendingApproval(
            approval_id=f"apr_{secrets.token_hex(6)}",
            chat_id=chat_id,
            requester_open_id=requester_open_id,
            action_type=action_type,
            document_id=document_id,
            doc_label=doc_label,
            summary=summary,
            preview_before=preview_before,
            preview_after=preview_after,
            payload=payload,
            status="pending",
            created_at=iso_utc(now),
            expires_at=iso_utc(now + timedelta(minutes=ttl_minutes)),
            updated_at=iso_utc(now),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO pending_approvals (
                    approval_id, chat_id, requester_open_id, action_type, document_id,
                    doc_label, summary, preview_before, preview_after, payload_json,
                    status, card_message_id, result_message, created_at, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval.approval_id,
                    approval.chat_id,
                    approval.requester_open_id,
                    approval.action_type,
                    approval.document_id,
                    approval.doc_label,
                    approval.summary,
                    approval.preview_before,
                    approval.preview_after,
                    json.dumps(approval.payload, ensure_ascii=False),
                    approval.status,
                    approval.card_message_id,
                    approval.result_message,
                    approval.created_at,
                    approval.expires_at,
                    approval.updated_at,
                ),
            )
        return approval

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> PendingApproval:
        data = dict(row)
        data["payload"] = json.loads(data.pop("payload_json"))
        return PendingApproval(**data)

    def get_pending_approval(self, approval_id: str) -> PendingApproval | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM pending_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_approval(row)

    def list_pending_approvals(
        self,
        chat_id: str,
        *,
        only_unnotified: bool = False,
    ) -> list[PendingApproval]:
        self.expire_stale_approvals()
        sql = "SELECT * FROM pending_approvals WHERE chat_id = ? AND status = 'pending'"
        if only_unnotified:
            sql += " AND card_message_id IS NULL"
        sql += " ORDER BY created_at ASC"
        with self._lock:
            rows = self._conn.execute(sql, (chat_id,)).fetchall()
            return [self._row_to_approval(r) for r in rows]

    def mark_approval_card_sent(self, approval_id: str, card_message_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE pending_approvals SET card_message_id = ?, updated_at = ? WHERE approval_id = ?",
                (card_message_id, iso_utc(), approval_id),
            )

    def transition_approval(
        self,
        approval_id: str,
        *,
        expected_status: ApprovalStatus,
        new_status: ApprovalStatus,
        result_message: str | None = None,
    ) -> bool:
        """Atomic compare-and-swap status transition to prevent duplicate execution."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE pending_approvals
                SET status = ?, result_message = COALESCE(?, result_message), updated_at = ?
                WHERE approval_id = ? AND status = ?
                """,
                (new_status, result_message, iso_utc(), approval_id, expected_status),
            )
            return cur.rowcount == 1

    def expire_stale_approvals(self) -> int:
        now_iso = iso_utc()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE pending_approvals
                SET status = 'expired', result_message = 'Approval request expired.', updated_at = ?
                WHERE status = 'pending' AND expires_at < ?
                """,
                (now_iso, now_iso),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Audit Logs
    # ------------------------------------------------------------------
    def append_audit_log(
        self,
        *,
        actor_open_id: str,
        chat_id: str,
        action: str,
        target: str,
        status: str,
        detail: dict[str, Any] | None = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO audit_logs (timestamp, actor_open_id, chat_id, action, target, status, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iso_utc(),
                    actor_open_id,
                    chat_id,
                    action,
                    target,
                    status,
                    json.dumps(detail or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_recent_audit_logs(
        self,
        *,
        limit: int = 20,
        chat_id: str | None = None,
    ) -> list[AuditLogEntry]:
        with self._lock:
            if chat_id:
                rows = self._conn.execute(
                    "SELECT * FROM audit_logs WHERE chat_id = ? ORDER BY id DESC LIMIT ?",
                    (chat_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out: list[AuditLogEntry] = []
            for r in rows:
                d = dict(r)
                d["detail"] = json.loads(d.pop("detail_json"))
                out.append(AuditLogEntry(**d))
            return out

    # ------------------------------------------------------------------
    # User OAuth Tokens (for Personal Cloud Drive / Wiki / Docs)
    # ------------------------------------------------------------------
    def get_oauth_token(self, account_key: str = "default") -> UserOAuthToken | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM oauth_tokens WHERE account_key = ?",
                (account_key,),
            ).fetchone()
            if row is None:
                return None
            return UserOAuthToken(**dict(row))

    def upsert_oauth_token(self, token: UserOAuthToken) -> UserOAuthToken:
        updated = token.model_copy(update={"updated_at": iso_utc()})
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO oauth_tokens (
                    account_key, access_token, refresh_token, scope,
                    expires_at, refresh_expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_key) DO UPDATE SET
                    access_token = excluded.access_token,
                    refresh_token = excluded.refresh_token,
                    scope = excluded.scope,
                    expires_at = excluded.expires_at,
                    refresh_expires_at = excluded.refresh_expires_at,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.account_key,
                    updated.access_token,
                    updated.refresh_token,
                    updated.scope,
                    updated.expires_at,
                    updated.refresh_expires_at,
                    updated.updated_at,
                ),
            )
        return updated

    def delete_oauth_token(self, account_key: str = "default") -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM oauth_tokens WHERE account_key = ?",
                (account_key,),
            )

    # ------------------------------------------------------------------
    # Persistent Goal Tasks (`/goal` autonomous supervision)
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_goal(row: sqlite3.Row) -> GoalTask:
        d = dict(row)
        d["reply_in_thread"] = bool(d.get("reply_in_thread", 0))
        d["phase_history"] = _decode_phase_history(d.pop("history_json", None))
        return GoalTask(**d)

    def create_goal_task(
        self,
        *,
        session_key: str,
        feishu_chat_id: str,
        requester_open_id: str,
        goal_prompt: str,
        task_kind: GoalTaskKind = "goal",
        model_override: str | None = None,
        interval_seconds: int = 900,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
        max_iterations: int = 0,
        next_run_at: str | None = None,
        card_message_id: str | None = None,
        last_summary: str = "",
        phase_history: list[dict[str, Any]] | None = None,
    ) -> GoalTask:
        now = utc_now()
        now_iso = iso_utc(now)
        prefix = "alarm" if task_kind in ("reminder", "agent_alarm") else "goal"
        goal = GoalTask(
            goal_id=f"{prefix}_{secrets.token_hex(4)}",
            task_kind=task_kind,
            session_key=session_key,
            feishu_chat_id=feishu_chat_id,
            reply_to_message_id=reply_to_message_id,
            reply_in_thread=reply_in_thread,
            requester_open_id=requester_open_id,
            goal_prompt=goal_prompt.strip(),
            status="active",
            model_override=(model_override or "").strip() or None,
            interval_seconds=interval_seconds,
            max_iterations=max_iterations,
            iteration_count=0,
            consecutive_failures=0,
            next_run_at=next_run_at or now_iso,
            last_run_at=None,
            last_summary=last_summary or "",
            last_note="",
            card_message_id=card_message_id,
            phase_history=_trim_phase_history(phase_history),
            created_at=now_iso,
            updated_at=now_iso,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO goal_tasks (
                    goal_id, task_kind, session_key, feishu_chat_id, reply_to_message_id, reply_in_thread,
                    requester_open_id, goal_prompt, status, model_override, interval_seconds, max_iterations,
                    iteration_count, consecutive_failures, next_run_at, last_run_at,
                    last_summary, last_note, card_message_id, history_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    goal.goal_id,
                    goal.task_kind,
                    goal.session_key,
                    goal.feishu_chat_id,
                    goal.reply_to_message_id,
                    1 if goal.reply_in_thread else 0,
                    goal.requester_open_id,
                    goal.goal_prompt,
                    goal.status,
                    goal.model_override,
                    goal.interval_seconds,
                    goal.max_iterations,
                    goal.iteration_count,
                    goal.consecutive_failures,
                    goal.next_run_at,
                    goal.last_run_at,
                    goal.last_summary,
                    goal.last_note,
                    goal.card_message_id,
                    json.dumps(goal.phase_history, ensure_ascii=False),
                    goal.created_at,
                    goal.updated_at,
                ),
            )
        return goal

    def get_goal_task(self, goal_id: str) -> GoalTask | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM goal_tasks WHERE goal_id = ?",
                (goal_id,),
            ).fetchone()
            return self._row_to_goal(row) if row is not None else None

    def list_goal_tasks(
        self,
        *,
        session_key: str | None = None,
        statuses: Sequence[GoalStatus] | None = None,
        limit: int = 30,
    ) -> list[GoalTask]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_key is not None:
            clauses.append("session_key = ?")
            params.append(session_key)
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM goal_tasks {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_goal(r) for r in rows]

    def list_due_goal_tasks(self, now: datetime | None = None) -> list[GoalTask]:
        cutoff = iso_utc(now or utc_now())
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM goal_tasks
                WHERE status = 'active' AND next_run_at <= ?
                ORDER BY next_run_at ASC
                """,
                (cutoff,),
            ).fetchall()
            return [self._row_to_goal(r) for r in rows]

    def update_goal_task(self, goal_id: str, **updates: Any) -> GoalTask | None:
        allowed = {
            "status",
            "model_override",
            "interval_seconds",
            "max_iterations",
            "iteration_count",
            "consecutive_failures",
            "next_run_at",
            "last_run_at",
            "last_summary",
            "last_note",
            "reply_to_message_id",
            "reply_in_thread",
            "card_message_id",
            "goal_prompt",
        }
        if "phase_history" in updates:
            updates = dict(updates)
            updates["history_json"] = json.dumps(
                _trim_phase_history(updates.pop("phase_history")), ensure_ascii=False
            )
            allowed.add("history_json")
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return self.get_goal_task(goal_id)
        if "reply_in_thread" in filtered:
            filtered["reply_in_thread"] = 1 if filtered["reply_in_thread"] else 0
        filtered["updated_at"] = iso_utc()

        assignments = ", ".join(f"{col} = ?" for col in filtered)
        values = [*filtered.values(), goal_id]
        with self._lock:
            self._conn.execute(
                f"UPDATE goal_tasks SET {assignments} WHERE goal_id = ?",
                values,
            )
            row = self._conn.execute(
                "SELECT * FROM goal_tasks WHERE goal_id = ?",
                (goal_id,),
            ).fetchone()
            return self._row_to_goal(row) if row is not None else None

    def rebind_session_goals(
        self,
        old_session_key: str,
        *,
        new_session_key: str,
        new_feishu_chat_id: str,
        new_reply_to_message_id: str | None,
        new_reply_in_thread: bool,
    ) -> int:
        """Rebind active/paused `/goal` and `/remind` tasks when a topic is migrated via `/rename`."""
        now_iso = iso_utc()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE goal_tasks
                SET session_key = ?,
                    feishu_chat_id = ?,
                    reply_to_message_id = ?,
                    reply_in_thread = ?,
                    card_message_id = NULL,
                    updated_at = ?
                WHERE session_key = ?
                  AND status IN ('active', 'paused')
                """,
                (
                    new_session_key,
                    new_feishu_chat_id,
                    new_reply_to_message_id,
                    1 if new_reply_in_thread else 0,
                    now_iso,
                    old_session_key,
                ),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Group Full-Context Storage, Incremental Cursors & Runtime Overrides
    # ------------------------------------------------------------------
    def record_group_message(
        self,
        *,
        message_id: str,
        chat_id: str,
        content: str,
        created_at_ms: int | None = None,
        thread_id: str | None = "",
        root_id: str | None = "",
        parent_id: str | None = "",
        sender_open_id: str | None = "",
        sender_name: str | None = "",
        sender_type: str = "user",
        msg_type: str = "text",
        retain_limit: int = 500,
    ) -> bool:
        """Idempotently record a group message and prune oldest rows per `chat_id` beyond `retain_limit`."""
        clean_msg_id = (message_id or "").strip()
        clean_chat_id = (chat_id or "").strip()
        if not clean_msg_id or not clean_chat_id:
            return False
        ts_ms = (
            int(created_at_ms)
            if created_at_ms is not None and int(created_at_ms) > 0
            else int(utc_now().timestamp() * 1000)
        )
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO group_messages (
                    message_id, chat_id, thread_id, root_id, parent_id,
                    sender_open_id, sender_name, sender_type, msg_type,
                    content, created_at_ms, inserted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_msg_id,
                    clean_chat_id,
                    str(thread_id or ""),
                    str(root_id or ""),
                    str(parent_id or ""),
                    str(sender_open_id or ""),
                    str(sender_name or ""),
                    str(sender_type or "user"),
                    str(msg_type or "text"),
                    str(content or ""),
                    ts_ms,
                    iso_utc(),
                ),
            )
            inserted = cur.rowcount == 1
            if inserted and retain_limit > 0:
                self._conn.execute(
                    """
                    DELETE FROM group_messages
                    WHERE chat_id = ?
                      AND rowid NOT IN (
                          SELECT rowid FROM group_messages
                          WHERE chat_id = ?
                          ORDER BY created_at_ms DESC, rowid DESC
                          LIMIT ?
                      )
                    """,
                    (clean_chat_id, clean_chat_id, int(retain_limit)),
                )
            return inserted

    def list_group_messages(
        self,
        chat_id: str,
        *,
        after_ms: int = 0,
        exclude_message_id: str = "",
        limit: int = 50,
        thread_id: str | None = None,
    ) -> list[GroupContextMessage]:
        """Return up to `limit` newest matching group messages in chronological (oldest-first) order.

        - `thread_id is None`: no thread filter (returns all messages in the chat)
        - `thread_id == ""`: main-chat messages only (`AND thread_id = ''`), excluding sub-topic chatter
        - `thread_id == "omt_..."`: strictly messages belonging to that thread/sub-topic
        """
        clean_chat_id = (chat_id or "").strip()
        if not clean_chat_id or limit <= 0:
            return []

        clauses = ["chat_id = ?"]
        params: list[Any] = [clean_chat_id]
        if after_ms > 0:
            clauses.append("created_at_ms > ?")
            params.append(int(after_ms))
        if exclude_message_id:
            clauses.append("message_id != ?")
            params.append(exclude_message_id)
        if thread_id is not None:
            clauses.append("thread_id = ?")
            params.append(thread_id)

        where = " AND ".join(clauses)
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    message_id, chat_id, thread_id, root_id, parent_id,
                    sender_open_id, sender_name, sender_type, msg_type,
                    content, created_at_ms, inserted_at
                FROM (
                    SELECT
                        message_id, chat_id, thread_id, root_id, parent_id,
                        sender_open_id, sender_name, sender_type, msg_type,
                        content, created_at_ms, inserted_at, rowid AS _rid
                    FROM group_messages
                    WHERE {where}
                    ORDER BY created_at_ms DESC, rowid DESC
                    LIMIT ?
                )
                ORDER BY created_at_ms ASC, _rid ASC
                """,
                params,
            ).fetchall()
            return [GroupContextMessage(**dict(r)) for r in rows]

    def get_group_message_by_id(
        self,
        chat_id: str,
        message_id: str,
    ) -> GroupContextMessage | None:
        """Look up a single cached group message by `(chat_id, message_id)`."""
        clean_chat_id = (chat_id or "").strip()
        clean_msg_id = (message_id or "").strip()
        if not clean_chat_id or not clean_msg_id:
            return None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    message_id, chat_id, thread_id, root_id, parent_id,
                    sender_open_id, sender_name, sender_type, msg_type,
                    content, created_at_ms, inserted_at
                FROM group_messages
                WHERE chat_id = ? AND message_id = ?
                LIMIT 1
                """,
                (clean_chat_id, clean_msg_id),
            ).fetchone()
            if row is None:
                return None
            return GroupContextMessage(**dict(row))

    def count_group_messages(self, chat_id: str) -> int:
        clean_chat_id = (chat_id or "").strip()
        if not clean_chat_id:
            return 0
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM group_messages WHERE chat_id = ?",
                (clean_chat_id,),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def list_recent_group_speakers(
        self,
        chat_id: str,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return distinct recent human speakers in `chat_id`, newest-active first."""
        clean_chat_id = (chat_id or "").strip()
        if not clean_chat_id or limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    gm.sender_open_id AS open_id,
                    COALESCE(
                        NULLIF(unc.display_name, ''),
                        NULLIF(MAX(gm.sender_name), ''),
                        ''
                    ) AS display_name,
                    MAX(gm.created_at_ms) AS last_seen_ms
                FROM group_messages gm
                LEFT JOIN user_name_cache unc ON unc.open_id = gm.sender_open_id
                WHERE gm.chat_id = ?
                  AND gm.sender_open_id != ''
                  AND gm.sender_type = 'user'
                GROUP BY gm.sender_open_id
                ORDER BY last_seen_ms DESC
                LIMIT ?
                """,
                (clean_chat_id, int(limit)),
            ).fetchall()
            return [
                {
                    "open_id": str(r["open_id"]),
                    "display_name": str(r["display_name"] or ""),
                    "last_seen_ms": int(r["last_seen_ms"] or 0),
                }
                for r in rows
            ]

    def get_group_context_cursor(self, session_key: str) -> tuple[int, str]:
        clean_key = (session_key or "").strip()
        if not clean_key:
            return (0, "")
        with self._lock:
            row = self._conn.execute(
                """
                SELECT last_created_at_ms, last_message_id
                FROM group_context_cursors
                WHERE session_key = ?
                """,
                (clean_key,),
            ).fetchone()
            if row is None:
                return (0, "")
            return (int(row["last_created_at_ms"] or 0), str(row["last_message_id"] or ""))

    def set_group_context_cursor(
        self,
        session_key: str,
        last_created_at_ms: int,
        last_message_id: str,
    ) -> None:
        clean_key = (session_key or "").strip()
        if not clean_key:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO group_context_cursors (
                    session_key, last_created_at_ms, last_message_id, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    last_created_at_ms = excluded.last_created_at_ms,
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                """,
                (clean_key, int(last_created_at_ms), str(last_message_id or ""), iso_utc()),
            )

    def get_group_policy_override(self, chat_id: str) -> dict[str, Any]:
        clean_chat_id = (chat_id or "").strip()
        if not clean_chat_id:
            return {}
        raw = self.get_runtime_setting(f"group_policy:{clean_chat_id}")
        if not raw:
            return {}
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return decoded if isinstance(decoded, dict) else {}

    def set_group_policy_override(self, chat_id: str, override: dict[str, Any]) -> None:
        clean_chat_id = (chat_id or "").strip()
        if not clean_chat_id:
            return
        key = f"group_policy:{clean_chat_id}"
        if not override:
            self.set_runtime_setting(key, None)
        else:
            self.set_runtime_setting(key, json.dumps(override, ensure_ascii=False))

    def list_group_policy_overrides(self) -> dict[str, dict[str, Any]]:
        """Return all persisted per-group runtime policy overrides keyed by `chat_id`."""
        prefix = "group_policy:"
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value FROM runtime_settings WHERE key LIKE 'group_policy:%' ORDER BY key ASC"
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row["key"] or "")
            if not key.startswith(prefix):
                continue
            chat_id = key[len(prefix) :].strip()
            if not chat_id or chat_id == "*":
                continue
            try:
                decoded = json.loads(str(row["value"] or ""))
            except (TypeError, ValueError):
                continue
            if isinstance(decoded, dict) and decoded:
                out[chat_id] = decoded
        return out

    def list_known_group_chat_ids(self) -> list[str]:
        """Collect distinct known group `chat_id`s from overrides, group messages, cursors, and group sessions."""
        found: set[str] = set()
        for cid in self.list_group_policy_overrides():
            base = cid.split("::thread::", 1)[0].strip()
            if base and base != "*":
                found.add(base)

        with self._lock:
            for row in self._conn.execute(
                "SELECT DISTINCT chat_id FROM group_messages WHERE chat_id != ''"
            ).fetchall():
                base = str(row["chat_id"] or "").split("::thread::", 1)[0].strip()
                if base and base != "*":
                    found.add(base)

            for row in self._conn.execute(
                "SELECT DISTINCT session_key FROM group_context_cursors WHERE session_key != ''"
            ).fetchall():
                base = str(row["session_key"] or "").split("::thread::", 1)[0].strip()
                if base and base != "*":
                    found.add(base)

            for row in self._conn.execute(
                """
                SELECT DISTINCT chat_id
                FROM chat_sessions
                WHERE chat_id LIKE '%::thread::%'
                   OR COALESCE(topic_root_message_id, '') != ''
                   OR COALESCE(topic_title, '') != ''
                """
            ).fetchall():
                base = str(row["chat_id"] or "").split("::thread::", 1)[0].strip()
                if base and base != "*":
                    found.add(base)

        return sorted(found)

    def get_cached_user_name(self, open_id: str) -> str | None:
        clean_id = (open_id or "").strip()
        if not clean_id:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT display_name FROM user_name_cache WHERE open_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            name = str(row["display_name"] or "").strip()
            return name or None

    def set_cached_user_name(self, open_id: str, name: str) -> None:
        clean_id = (open_id or "").strip()
        cleaned = (name or "").strip()
        if not clean_id:
            return
        with self._lock:
            if not cleaned:
                self._conn.execute("DELETE FROM user_name_cache WHERE open_id = ?", (clean_id,))
            else:
                self._conn.execute(
                    """
                    INSERT INTO user_name_cache (open_id, display_name, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(open_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        updated_at = excluded.updated_at
                    """,
                    (clean_id, cleaned, iso_utc()),
                )
