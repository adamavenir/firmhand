"""Freeze local transcript images once and expand their session-relative references only for requests."""
from __future__ import annotations

import base64
import hashlib
import os
import re
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable


PREFIX = "firmhand-image:"
DIRECTORY = "image-blobs"
MAX_BYTES = 20_000_000


def image_mime(data: bytes) -> str:
    """Supported image MIME sniffed from the leading bytes, or "" when the payload is not one.

    The extension is not evidence: a .png that is an HTML error page, a truncated download or a placeholder will be
    rejected by the API for the whole request, and because the part stays in the transcript every later turn (and every
    crash resume) fails the same way. Sniffing keeps a bad file a tool error the model can see and work around."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def _read(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise ValueError("image does not exist or is not a regular file.")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("image is too large.")
    if not image_mime(data):
        raise ValueError("not a supported PNG, JPEG, GIF or WEBP image.")
    return data


def local_data(raw: str, workdir: Path, home: Path | None = None, limit: int = MAX_BYTES) -> bytes:
    if raw.lower().startswith("file:"):
        url = urllib.parse.urlsplit(raw)
        if url.netloc.lower() not in ("", "localhost") or not url.path.startswith("/"):
            raise ValueError("not a local file URL.")
        raw = urllib.parse.unquote(url.path, errors="strict")
    if "\x00" in raw:
        raise ValueError("local image path contains a NUL byte.")
    path = (workdir / Path(raw).expanduser()).resolve()
    roots = [workdir, Path(tempfile.gettempdir()), Path("/tmp")]
    if home and not (home / "images").is_symlink():
        roots.append(home / "images")
    if not any(root.resolve() in path.parents for root in roots):
        raise ValueError("image is outside the working, attachment and temporary directories.")
    return _read(path, limit)


def store(home: Path, data: bytes) -> str:
    folder = home / DIRECTORY
    folder.mkdir(mode=0o700, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("invalid image storage directory.")
    digest = hashlib.sha256(data).hexdigest()
    target = folder / digest
    if not target.exists():
        # Publish a complete snapshot even if a different process opens the conversation during the write.
        file = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        try:
            with file:
                file.write(data)
            os.replace(file.name, target)
        finally:
            Path(file.name).unlink(missing_ok=True)
    return PREFIX + digest


def _url(block: dict[str, Any]) -> str | None:
    kind = block.get("type")
    if kind == "image":
        source = block.get("source") or {}
        if isinstance(source, dict):
            if source.get("type") == "base64" and source.get("data"):
                return None
            if source.get("type") == "url" and source.get("url"):
                return source["url"]
        return block.get("path")
    if kind in ("image_url", "input_image"):
        raw = block.get("image_url")
        while isinstance(raw, dict):
            raw = raw.get("url") or raw.get("image_url")
        return raw or block.get("path")
    return None


def _replace(items: list[dict[str, Any]], provider: str, convert: Callable[[str], str | None]) -> list[dict[str, Any]]:
    def part(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            return message(block)
        url = _url(block)
        if not isinstance(url, str) or not url:
            return block
        cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}
        try:
            value = convert(url)
        except (OSError, ValueError, RuntimeError) as exc:
            kind = "input_text" if provider == "openai-responses" else "text"
            reason = (exc.strerror or "could not read image") if isinstance(exc, OSError) else str(exc)
            return {"type": kind, "text": "[harness] image not sent: " + reason, **cache}
        if value is None:
            return block
        detail = block.get("detail")
        raw = block.get("image_url")
        if isinstance(raw, dict):
            detail = raw.get("detail", detail)
        options = {"detail": detail} if detail in ("auto", "low", "high") else {}
        if provider == "anthropic":
            if value.startswith(PREFIX):
                source = {"type": "url", "url": value}
            else:
                mime, data = value[5:].split(";base64,", 1)
                source = {"type": "base64", "media_type": mime, "data": data}
            return {"type": "image", "source": source, **cache}
        if provider == "openai-responses":
            return {"type": "input_image", "image_url": value, **options}
        return {"type": "image_url", "image_url": {"url": value, **options}, **cache}

    def message(item: dict[str, Any]) -> dict[str, Any]:
        old = item["content"]
        new = [part(b) for b in old]
        return item if all(a is b for a, b in zip(old, new)) else {**item, "content": new}

    # Never interpret a path in free text, an assistant response, or a tool's arguments as an attachment.
    result = [message(m) if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list)
              else m for m in items]
    return items if all(a is b for a, b in zip(items, result)) else result


def capture(agent: Any) -> list[dict[str, Any]]:
    def freeze(url: str) -> str | None:
        if url[:5].lower() != "file:" and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
            return None
        workdir = Path(agent.cfg.get("workdir") or "/app")
        cap = agent.cfg.get("image_max_bytes")
        limit = min(cap, MAX_BYTES) if type(cap) is int and cap > 0 else MAX_BYTES
        return store(agent.h, local_data(url, workdir, agent.h, limit))

    return _replace(agent.items, agent.provider.name, freeze)


def snapshot_url(home: Path, url: str) -> str:
    """Resolve only verified snapshots, never a path or remote URL from a conversation."""
    if not isinstance(url, str) or not url.startswith(PREFIX):
        raise ValueError("invalid image snapshot.")
    digest = url[len(PREFIX):]
    folder = home / DIRECTORY
    if not re.fullmatch("[0-9a-f]{64}", digest) or folder.is_symlink() or (folder / digest).is_symlink():
        raise ValueError("invalid image snapshot.")
    data = _read(folder / digest, MAX_BYTES)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("image snapshot has changed.")
    return f"data:{image_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"


def outgoing(agent: Any, provider: str) -> list[dict[str, Any]]:
    encoded: dict[str, str] = {}

    def expand(url: str) -> str | None:
        if not url.startswith(PREFIX):
            return None
        if url in encoded:
            return encoded[url]
        encoded[url] = snapshot_url(agent.h, url)
        return encoded[url]

    return _replace(agent.items, provider, expand)
