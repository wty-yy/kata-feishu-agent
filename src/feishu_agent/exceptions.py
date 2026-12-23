"""Typed exception hierarchy for feishu-agent."""

from __future__ import annotations


class FeishuAgentError(Exception):
    """Base exception for all feishu-agent errors."""


class ConfigError(FeishuAgentError):
    """Raised when configuration or secrets are missing or invalid."""


class AuthorizationError(FeishuAgentError):
    """Raised when a sender, chat, workspace, or document is not authorized."""


class FeishuAPIError(FeishuAgentError):
    """Raised when a Feishu Open Platform API call fails."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        log_id: str | None = None,
    ) -> None:
        self.code = code
        self.log_id = log_id
        parts = [message]
        if code is not None:
            parts.append(f"code={code}")
        if log_id:
            parts.append(f"log_id={log_id}")
        super().__init__(" | ".join(parts))


class DocumentAccessError(FeishuAgentError):
    """Raised when a document cannot be resolved or accessed."""


class ApprovalError(FeishuAgentError):
    """Base error for tiered write-protection approvals."""


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval ID does not exist."""


class ApprovalExpiredError(ApprovalError):
    """Raised when an approval request has expired."""


class ApprovalForbiddenError(ApprovalError):
    """Raised when an actor is not allowed to confirm or cancel an approval."""


class ApprovalStateError(ApprovalError):
    """Raised when an approval is no longer in pending state."""


class AgyExecutionError(FeishuAgentError):
    """Raised when invoking the agy CLI fails."""


class AgyTimeoutError(AgyExecutionError):
    """Raised when an agy turn exceeds its configured timeout."""


class AgyCancelledError(AgyExecutionError):
    """Raised when an in-flight agy turn is cancelled by the user."""
