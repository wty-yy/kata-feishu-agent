"""Feishu Open Platform API client, Docx/Wiki service, cards, media, and WebSocket bridge."""

from feishu_agent.feishu.cards import (
    build_approval_card,
    build_approval_resolved_card,
    build_batch_approval_card,
    build_batch_approval_resolved_card,
    build_error_card,
    build_help_card,
    build_result_card,
    build_status_card,
    build_streaming_card,
    build_thinking_card,
)
from feishu_agent.feishu.client import LarkFeishuClient
from feishu_agent.feishu.docs_service import FeishuDocService, parse_doc_target
from feishu_agent.feishu.markdown_to_docx import (
    build_table_descendant_payloads,
    docx_blocks_to_markdown,
    markdown_inline_to_elements,
    markdown_to_docx_blocks,
    summarize_blocks,
)
from feishu_agent.feishu.media import MediaManager
from feishu_agent.feishu.oauth import (
    DEFAULT_USER_OAUTH_SCOPES,
    FeishuUserAuthManager,
    build_authorize_url,
    run_local_oauth_flow,
)
from feishu_agent.feishu.sheets import parse_sheet_target
from feishu_agent.feishu.ws_bridge import (
    FeishuWSBridge,
    is_bot_mentioned,
    parse_card_action_event,
    parse_im_message_event,
    render_mentions_as_names,
    run_handshake,
    strip_bot_mentions,
)

__all__ = [
    "DEFAULT_USER_OAUTH_SCOPES",
    "FeishuDocService",
    "FeishuUserAuthManager",
    "FeishuWSBridge",
    "LarkFeishuClient",
    "MediaManager",
    "build_approval_card",
    "build_approval_resolved_card",
    "build_batch_approval_card",
    "build_batch_approval_resolved_card",
    "build_authorize_url",
    "build_error_card",
    "build_help_card",
    "build_result_card",
    "build_status_card",
    "build_streaming_card",
    "build_table_descendant_payloads",
    "build_thinking_card",
    "docx_blocks_to_markdown",
    "is_bot_mentioned",
    "markdown_inline_to_elements",
    "markdown_to_docx_blocks",
    "parse_card_action_event",
    "parse_doc_target",
    "parse_im_message_event",
    "parse_sheet_target",
    "render_mentions_as_names",
    "run_handshake",
    "run_local_oauth_flow",
    "strip_bot_mentions",
    "summarize_blocks",
]
