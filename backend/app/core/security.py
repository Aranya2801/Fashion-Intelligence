"""Password hashing (Argon2id) and JWT access tokens."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import get_settings

_pwd = CryptContext(schemes=["argon2"], deprecated="auto")


def hash_password(p: str) -> str:
    return _pwd.hash(p)


def verify_password(p: str, h: str) -> bool:
    return _pwd.verify(p, h)


def create_access_token(subject: str, minutes: int | None = None) -> str:
    s = get_settings()
    exp = datetime.now(UTC) + timedelta(minutes=minutes or s.access_token_minutes)
    return jwt.encode({"sub": subject, "exp": exp, "typ": "access"}, s.jwt_secret, algorithm=s.jwt_algorithm)


def decode_token(token: str) -> str | None:
    s = get_settings()
    try:
        data = jwt.decode(token, s.jwt_secret, algorithms=[s.jwt_algorithm])
        return data.get("sub") if data.get("typ") == "access" else None
    except JWTError:
        return None
