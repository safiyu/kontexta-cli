"""Multimodal @file attachment parsing and SDK media payload construction."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
DOCUMENT_EXTS: frozenset[str] = frozenset({".pdf"})
AUDIO_EXTS: frozenset[str] = frozenset({".mp3", ".wav", ".ogg", ".flac", ".m4a"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".webm"})
SUPPORTED_MEDIA_EXTS: frozenset[str] = IMAGE_EXTS | DOCUMENT_EXTS | AUDIO_EXTS | VIDEO_EXTS

# Match @ followed by either a double-quoted path or a bare path token,
# only when preceded by start-of-string, whitespace, or opening paren/bracket (so emails like a@b.com are ignored).
_AT_PATH_RE = re.compile(r'(?:(?<=^)|(?<=[\s(\[]))@(?:"([^"]+)"|(\S+))')


def is_supported_media(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_MEDIA_EXTS


def resolve_media_path(raw: str, cwd: str = ".") -> str | None:
    """Resolves a media file path relative to cwd (or absolute/~) if it exists and is supported."""
    expanded = os.path.expanduser(raw.strip())
    if not expanded or not is_supported_media(expanded):
        return None
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = Path(cwd) / candidate
    if candidate.is_file():
        return str(candidate.resolve())
    return None


def extract_media_attachments(prompt: str, cwd: str = ".") -> tuple[str, list[str], list[str]]:
    """Extracts supported @media attachments from a prompt.

    Returns (cleaned_prompt, valid_abs_paths, warnings).
    Non-media tokens like @9000, @cloud, @foo.py, and emails like a@b.com are left untouched.
    """
    if not prompt or "@" not in prompt:
        return prompt, [], []

    valid_paths: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1) if match.group(1) is not None else match.group(2)
        if not raw:
            return match.group(0)
        # Strip trailing punctuation on unquoted tokens
        trimmed = raw.rstrip(".,;:!?)")
        if not is_supported_media(trimmed):
            return match.group(0)
        resolved = resolve_media_path(trimmed, cwd=cwd)
        if resolved is None:
            warnings.append(f"Attachment not found: {trimmed}")
            return match.group(0)
        if resolved not in seen:
            seen.add(resolved)
            valid_paths.append(resolved)
        trailing = raw[len(trimmed):] if match.group(1) is None else ""
        return trailing

    cleaned = _AT_PATH_RE.sub(_replace, prompt)
    if valid_paths:
        # Clean up stray spaces before punctuation and collapse double spaces left by stripped tokens
        cleaned = re.sub(r"[ \t]+([,.;:!?)\]])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        if not cleaned:
            cleaned = "Inspect the attached file(s)."
    return cleaned, valid_paths, warnings


def load_media_payload(prompt: str, paths: list[str]) -> tuple[str | list[Any], list[str]]:
    """Wraps text + media paths into an SDK-compatible sequence using google.antigravity.from_file.

    Returns (payload, warnings) so callers can surface load errors instead of silently dropping files.
    """
    if not paths:
        return prompt, []
    try:
        from google.antigravity import from_file
    except Exception as exc:
        return prompt, [f"Media loader unavailable: {exc}"]

    media_objs: list[Any] = []
    warnings: list[str] = []
    for p in paths:
        try:
            media_objs.append(from_file(p))
        except Exception as exc:
            warnings.append(f"Failed to attach '{p}': {exc}")
    if not media_objs:
        return prompt, warnings
    return [prompt, *media_objs], warnings


def build_multimodal_payload(prompt: str, paths: list[str]) -> str | list[Any]:
    """Wraps text + media paths into an SDK-compatible sequence using google.antigravity.from_file."""
    payload, _ = load_media_payload(prompt, paths)
    return payload


def format_media_fallback_text(prompt: str, paths: list[str]) -> str:
    """Plain-text fallback when sending attachments to backends without native media parts."""
    if not paths:
        return prompt
    lines = [prompt] if prompt else []
    for p in paths:
        lines.append(f"[Attached media: {p}]")
    return "\n".join(lines)
