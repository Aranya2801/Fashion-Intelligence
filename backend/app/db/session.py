from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


_engine = None
_SessionLocal = None


def engine():
    global _engine, _SessionLocal
    if _engine is None:
        s = get_settings()
        kw = {"connect_args": {"check_same_thread": False}} if s.is_sqlite else {"pool_pre_ping": True}
        _engine = create_engine(s.database_url, future=True, **kw)
        if s.is_sqlite:
            @event.listens_for(_engine, "connect")
            def _fk(dbapi_conn, _):  # enforce FKs on SQLite
                dbapi_conn.execute("PRAGMA foreign_keys=ON")
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def reset_engine():
    global _engine, _SessionLocal
    _engine, _SessionLocal = None, None


def get_db() -> Iterator[Session]:
    engine()
    db = _SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
