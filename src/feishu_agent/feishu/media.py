"""Incoming Feishu message attachment downloader with strict path-traversal sanitization."""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Any, Literal

from feishu_agent.models import AttachmentRef, IncomingMessage
from feishu_agent.protocols import FeishuClientProtocol

_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
_TURN_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_FILENAME_LENGTH = 120


def detect_image_format(data: bytes) -> tuple[str, str]:
    """Detect image file extension and MIME type from magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif", "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if data.startswith(b"BM"):
        return ".bmp", "image/bmp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return ".tiff", "image/tiff"
    return ".png", "image/png"


def sanitize_path_segment(value: str, *, fallback: str = "turn") -> str:
    """Sanitize a directory segment (such as turn_id) to safe ASCII characters."""
    cleaned = _TURN_ID_SAFE_RE.sub("_", value.strip()).strip("._-")
    if not cleaned:
        return fallback
    return cleaned[:64]


def sanitize_filename(raw_name: str, *, fallback: str) -> str:
    """Sanitize an untrusted filename against path traversal, dotfiles, and control chars."""
    # Split on both POSIX and Windows separators and take the final non-empty segment
    normalized = raw_name.replace("\x00", "").replace("\\", "/")
    parts = [p.strip() for p in normalized.split("/") if p.strip() and p.strip() not in (".", "..")]
    candidate = parts[-1] if parts else ""

    # Replace forbidden characters and strip leading dots/spaces to prevent dotfiles or traversal
    candidate = _UNSAFE_FILENAME_CHARS_RE.sub("_", candidate)
    candidate = candidate.lstrip(". ").rstrip(" ")

    # Collapse repeated underscores and prevent sneaky ".." inside names
    while ".." in candidate:
        candidate = candidate.replace("..", "_")
    candidate = re.sub(r"_+", "_", candidate).strip("._ ")

    if not candidate or candidate in (".", ".."):
        return fallback

    if len(candidate) > _MAX_FILENAME_LENGTH:
        p = Path(candidate)
        suffix = p.suffix[:16]
        stem_budget = max(1, _MAX_FILENAME_LENGTH - len(suffix))
        candidate = p.stem[:stem_budget].rstrip("._ ") + suffix
        if not candidate:
            return fallback

    return candidate


def _extract_post_resources(raw_content: dict[str, Any]) -> list[tuple[Literal["image", "file"], str, str | None]]:
    """Extract embedded `img` (and optional `media`) resources from a Feishu `post` payload."""
    blocks_lists: list[Any] = []

    if isinstance(raw_content.get("content"), list):
        blocks_lists.append(raw_content["content"])
    else:
        # Localized post structure: {"zh_cn": {"title": ..., "content": [[...]]}, ...}
        for value in raw_content.values():
            if isinstance(value, dict) and isinstance(value.get("content"), list):
                blocks_lists.append(value["content"])

    found: list[tuple[Literal["image", "file"], str, str | None]] = []
    seen_keys: set[tuple[str, str]] = set()

    for paragraph_list in blocks_lists:
        for line in paragraph_list:
            if not isinstance(line, list):
                continue
            for item in line:
                if not isinstance(item, dict):
                    continue
                tag = str(item.get("tag") or "").lower()
                if tag == "img":
                    image_key = str(item.get("image_key") or "").strip()
                    if image_key and ("image", image_key) not in seen_keys:
                        seen_keys.add(("image", image_key))
                        found.append(("image", image_key, None))
                elif tag == "media":
                    file_key = str(item.get("file_key") or "").strip()
                    if file_key and ("file", file_key) not in seen_keys:
                        seen_keys.add(("file", file_key))
                        file_name = item.get("file_name")
                        found.append(
                            ("file", file_key, str(file_name) if isinstance(file_name, str) else None)
                        )
    return found


class MediaManager:
    """Downloads and stages incoming Feishu message images and files under a scoped media directory."""

    def __init__(self, client: FeishuClientProtocol, media_dir: Path) -> None:
        self.client = client
        self.media_dir = Path(media_dir).expanduser().resolve()

    def _unique_destination(self, target_dir: Path, safe_name: str) -> Path:
        candidate = (target_dir / safe_name).resolve()
        if not candidate.is_relative_to(target_dir):
            raise ValueError(f"Refusing to write attachment outside media directory: {safe_name!r}")

        if not candidate.exists():
            return candidate

        p = Path(safe_name)
        stem = p.stem or "attachment"
        suffix = p.suffix
        counter = 1
        while True:
            alt = (target_dir / f"{stem}_{counter}{suffix}").resolve()
            if not alt.is_relative_to(target_dir):
                raise ValueError(f"Refusing to write attachment outside media directory: {alt}")
            if not alt.exists():
                return alt
            counter += 1

    def _save_resource(
        self,
        *,
        target_dir: Path,
        message_id: str,
        kind: Literal["image", "file"],
        file_key: str,
        raw_file_name: str | None = None,
    ) -> AttachmentRef:
        data = self.client.download_message_resource(message_id, file_key, kind)

        if kind == "image":
            ext, mime_type = detect_image_format(data)
            safe_key = sanitize_path_segment(file_key, fallback="image")
            fallback_name = f"{safe_key}{ext}"
            if raw_file_name:
                safe_name = sanitize_filename(raw_file_name, fallback=fallback_name)
                if not Path(safe_name).suffix:
                    safe_name = f"{safe_name}{ext}"
            else:
                safe_name = fallback_name
        else:
            safe_key = sanitize_path_segment(file_key, fallback="file")
            fallback_name = f"{safe_key}.bin"
            safe_name = (
                sanitize_filename(raw_file_name, fallback=fallback_name)
                if raw_file_name
                else fallback_name
            )
            guessed_mime, _ = mimetypes.guess_type(safe_name)
            mime_type = guessed_mime or "application/octet-stream"

        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self._unique_destination(target_dir, safe_name)
        dest_path.write_bytes(data)

        return AttachmentRef(
            kind=kind,
            file_key=file_key,
            file_name=dest_path.name,
            local_path=str(dest_path),
            mime_type=mime_type,
            size_bytes=len(data),
        )

    def download_incoming_attachments(
        self,
        message: IncomingMessage,
        turn_id: str,
    ) -> list[AttachmentRef]:
        """Download any image/file attachments from an incoming Feishu message."""
        msg_type = (message.msg_type or "").strip().lower()
        raw = message.raw_content or {}

        resources: list[tuple[Literal["image", "file"], str, str | None]] = []

        if msg_type == "image":
            image_key = str(raw.get("image_key") or "").strip()
            if image_key:
                raw_name = raw.get("file_name")
                resources.append(
                    ("image", image_key, str(raw_name) if isinstance(raw_name, str) else None)
                )
        elif msg_type == "file":
            file_key = str(raw.get("file_key") or "").strip()
            if file_key:
                raw_name = raw.get("file_name")
                resources.append(
                    ("file", file_key, str(raw_name) if isinstance(raw_name, str) else None)
                )
        elif msg_type == "post":
            resources.extend(_extract_post_resources(raw))
        else:
            return []

        if not resources:
            return []

        safe_turn_dir = sanitize_path_segment(turn_id, fallback="turn")
        target_dir = (self.media_dir / safe_turn_dir).resolve()
        if not target_dir.is_relative_to(self.media_dir):
            raise ValueError(f"Invalid turn_id escaped media_dir: {turn_id!r}")

        attachments: list[AttachmentRef] = []
        for kind, file_key, raw_name in resources:
            attachments.append(
                self._save_resource(
                    target_dir=target_dir,
                    message_id=message.message_id,
                    kind=kind,
                    file_key=file_key,
                    raw_file_name=raw_name,
                )
            )
        return attachments
