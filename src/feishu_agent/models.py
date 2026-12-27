"""Shared domain models and data transfer objects across all feishu-agent modules."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DocTargetType = Literal["docx", "wiki"]
ChatType = Literal["p2p", "group"]
ApprovalActionType = Literal[
    "replace_block",
    "delete_blocks",
    "move_drive_file",
    "delete_drive_file",
]
ApprovalStatus = Literal["pending", "approved", "executed", "cancelled", "expired", "failed"]
GoalStatus = Literal["active", "paused", "completed", "failed", "cancelled"]
GoalTaskKind = Literal["goal", "reminder", "agent_alarm"]
AgyEventType = Literal["init", "text_delta", "tool_call", "tool_result", "status", "result", "error"]


class DocRef(BaseModel):
    """Normalized reference to a Feishu cloud document or Wiki node."""

    alias: str | None = None
    raw_target: str
    target_type: DocTargetType
    token: str
    document_id: str | None = None
    title: str | None = None
    url: str | None = None


class DocBlockSummary(BaseModel):
    """Simplified summary of a Feishu Docx block for outlining and editing."""

    block_id: str
    parent_id: str | None = None
    block_type: int
    block_type_name: str
    text: str = ""
    level: int = 0
    children_ids: list[str] = Field(default_factory=list)


class DocContent(BaseModel):
    """Structured content of a Feishu Docx document."""

    document_id: str
    title: str = ""
    revision_id: int | None = None
    markdown: str = ""
    raw_text: str = ""
    blocks: list[DocBlockSummary] = Field(default_factory=list)


class AttachmentRef(BaseModel):
    """Locally staged image or file downloaded from an incoming Feishu message."""

    kind: Literal["image", "file"]
    file_key: str
    file_name: str
    local_path: str
    mime_type: str | None = None
    size_bytes: int | None = None


class IncomingMessage(BaseModel):
    """Normalized incoming Feishu IM message event (`im.message.receive_v1`)."""

    event_id: str
    message_id: str
    chat_id: str
    chat_type: ChatType
    sender_open_id: str
    sender_type: str = "user"
    msg_type: str
    text: str = ""
    raw_content: dict[str, Any] = Field(default_factory=dict)
    mentions: list[dict[str, Any]] = Field(default_factory=list)
    root_id: str | None = None
    parent_id: str | None = None
    thread_id: str | None = None
    attachments: list[AttachmentRef] = Field(default_factory=list)


class CardActionEvent(BaseModel):
    """Normalized incoming Feishu card callback (`card.action.trigger`)."""

    event_id: str | None = None
    operator_open_id: str
    open_message_id: str = ""
    chat_id: str | None = None
    action_value: dict[str, Any] = Field(default_factory=dict)
    option: str | None = None


class ChatSession(BaseModel):
    """Persistent chat-level state mapping a Feishu chat to workspace, doc, and agy conversation."""

    chat_id: str
    workspace_name: str
    doc_alias: str
    agy_conversation_id: str | None = None
    model_override: str | None = None
    account_override: str | None = None
    auto_approve_mode: str | None = None
    topic_title: str | None = None
    topic_root_message_id: str | None = None
    topic_created_at: str | None = None
    updated_at: str


class ActiveTurn(BaseModel):
    """Short-lived turn token binding an in-flight agy invocation to its verified Feishu requester."""

    turn_token: str
    chat_id: str
    requester_open_id: str
    workspace_name: str
    doc_alias: str
    reply_to_message_id: str | None = None
    reply_in_thread: bool = False
    created_at: str
    expires_at: str


class PendingApproval(BaseModel):
    """A staged high-risk document modification awaiting explicit user approval."""

    approval_id: str
    chat_id: str
    requester_open_id: str
    action_type: ApprovalActionType
    document_id: str
    doc_label: str
    summary: str
    preview_before: str = ""
    preview_after: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    status: ApprovalStatus = "pending"
    card_message_id: str | None = None
    result_message: str | None = None
    created_at: str
    expires_at: str
    updated_at: str


class UserOAuthToken(BaseModel):
    """Persisted Feishu OAuth 2.0 user token bundle for personal Cloud Drive & Docs access."""

    account_key: str = "default"
    access_token: str
    refresh_token: str = ""
    scope: str = ""
    expires_at: str
    refresh_expires_at: str = ""
    updated_at: str


class AuditLogEntry(BaseModel):
    """Immutable audit record for document reads/writes, approvals, and sensitive events."""

    id: int | None = None
    timestamp: str
    actor_open_id: str
    chat_id: str
    action: str
    target: str
    status: str
    detail: dict[str, Any] = Field(default_factory=dict)


class AgyStreamEvent(BaseModel):
    """Normalized streaming event parsed from `agy --output-format stream-json`."""

    event_type: AgyEventType
    conversation_id: str | None = None
    text: str = ""
    step_type: str | None = None
    state: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class AgyTurnResult(BaseModel):
    """Final result of a single headless `agy` execution turn."""

    conversation_id: str | None = None
    status: str
    response: str
    duration_seconds: float = 0.0
    num_turns: int = 1
    usage: dict[str, Any] = Field(default_factory=dict)
    stderr: str = ""
    returncode: int = 0


class GoalTask(BaseModel):
    """Persistent autonomous `/goal` supervision or scheduled alarm/reminder surviving restarts via SQLite."""

    goal_id: str
    task_kind: GoalTaskKind = "goal"
    session_key: str
    feishu_chat_id: str
    reply_to_message_id: str | None = None
    reply_in_thread: bool = False
    requester_open_id: str
    goal_prompt: str
    status: GoalStatus = "active"
    model_override: str | None = None
    interval_seconds: int = 900
    max_iterations: int = 0
    iteration_count: int = 0
    consecutive_failures: int = 0
    next_run_at: str
    last_run_at: str | None = None
    last_summary: str = ""
    last_note: str = ""
    card_message_id: str | None = None
    phase_history: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    updated_at: str
