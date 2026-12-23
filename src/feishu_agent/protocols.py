"""Shared structural interfaces (Protocols) decoupling Feishu API, Docx service, MCP, Agy runner, and Bridge."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from feishu_agent.models import AgyStreamEvent, AgyTurnResult, DocContent, DocRef, PendingApproval


@runtime_checkable
class FeishuClientProtocol(Protocol):
    """Low-level Feishu Open Platform REST API abstraction (real lark-oapi client or test fake)."""

    def send_text_message(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str: ...

    def send_card_message(
        self,
        chat_id: str,
        card: dict[str, Any],
        *,
        reply_to_message_id: str | None = None,
        reply_in_thread: bool = False,
    ) -> str: ...

    def update_card_message(self, message_id: str, card: dict[str, Any]) -> None: ...

    def delete_message(self, message_id: str) -> None: ...

    def download_message_resource(
        self,
        message_id: str,
        file_key: str,
        resource_type: Literal["image", "file"],
    ) -> bytes: ...

    def resolve_wiki_node(self, node_token: str) -> dict[str, Any]: ...

    def get_document_meta(self, document_id: str) -> dict[str, Any]: ...

    def get_document_raw_content(self, document_id: str) -> str: ...

    def list_document_blocks(self, document_id: str) -> list[dict[str, Any]]: ...

    def create_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        children: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]: ...

    def create_block_descendant(
        self,
        document_id: str,
        parent_block_id: str,
        children_id: list[str],
        descendants: list[dict[str, Any]],
        *,
        index: int = -1,
    ) -> list[dict[str, Any]]: ...

    def update_block_text(
        self,
        document_id: str,
        block_id: str,
        elements: list[dict[str, Any]],
    ) -> dict[str, Any]: ...

    def delete_block_children(
        self,
        document_id: str,
        parent_block_id: str,
        start_index: int,
        end_index: int,
    ) -> None: ...

    def upload_media_for_docx_image(
        self,
        image_block_id: str,
        file_name: str,
        file_bytes: bytes,
    ) -> str: ...

    def replace_image_block(
        self,
        document_id: str,
        image_block_id: str,
        file_token: str,
    ) -> dict[str, Any]: ...

    def verify_credentials(self) -> dict[str, Any]: ...


@runtime_checkable
class DocsServiceProtocol(Protocol):
    """High-level Feishu Docx & Wiki operations used by both the MCP server and the approval executor."""

    def list_configured_docs(self) -> list[dict[str, str]]: ...

    def resolve_doc(self, target_or_alias: str) -> DocRef: ...

    def read_doc(self, target_or_alias: str, *, max_chars: int = 30000) -> DocContent: ...

    def get_outline(self, target_or_alias: str) -> dict[str, Any]: ...

    def append_markdown(
        self,
        target_or_alias: str,
        markdown: str,
        *,
        parent_block_id: str | None = None,
        after_block_id: str | None = None,
    ) -> dict[str, Any]: ...

    def upload_image_to_doc(
        self,
        target_or_alias: str,
        local_image_path: str,
        *,
        caption: str | None = None,
        parent_block_id: str | None = None,
    ) -> dict[str, Any]: ...

    def prepare_replace_block(
        self,
        target_or_alias: str,
        block_id: str,
        new_markdown: str,
    ) -> dict[str, Any]: ...

    def prepare_delete_blocks(
        self,
        target_or_alias: str,
        block_ids: list[str],
    ) -> dict[str, Any]: ...

    def execute_approved_action(self, approval: PendingApproval) -> dict[str, Any]: ...


StreamEventCallback = Callable[[AgyStreamEvent], Awaitable[None] | None]


@runtime_checkable
class AgyRunnerProtocol(Protocol):
    """Headless `agy` CLI execution interface."""

    async def run_turn(
        self,
        *,
        prompt: str,
        workspace_path: Path,
        conversation_id: str | None = None,
        model: str | None = None,
        binary: str | None = None,
        on_event: StreamEventCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AgyTurnResult: ...
