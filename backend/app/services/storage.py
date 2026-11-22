"""
Private image storage.

Images live under <storage_dir>/<user_id>/<random>.<ext>, are never served
statically, and are only returned through an authenticated endpoint that
checks ownership. Body photographs are deleted right after analysis unless
the user has explicitly consented to retention (PRIVACY.md).
"""
from __future__ import annotations

import hashlib
import io
import os
import secrets
from pathlib import Path

from PIL import Image

from app.core.config import get_settings

ALLOWED = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/heic": "heic"}


class UploadRejected(ValueError):
    pass


def validate_image(data: bytes, media_type: str) -> str:
    s = get_settings()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise UploadRejected(f"Image exceeds {s.max_upload_mb} MB.")
    if media_type not in ALLOWED:
        raise UploadRejected(f"Unsupported image type {media_type}.")
    try:
        im = Image.open(io.BytesIO(data))
        im.verify()
    except Exception as exc:
        raise UploadRejected("File is not a valid image.") from exc
    return media_type


def save(user_id: str, data: bytes, media_type: str) -> tuple[str, str]:
    d = Path(get_settings().storage_dir) / user_id
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = f"{secrets.token_hex(16)}.{ALLOWED.get(media_type, 'bin')}"
    p = d / name
    p.write_bytes(data)
    os.chmod(p, 0o600)
    return str(p), hashlib.sha256(data).hexdigest()


def load(path: str) -> bytes:
    return Path(path).read_bytes()


def delete(path: str) -> None:
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
