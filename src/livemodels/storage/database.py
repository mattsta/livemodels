"""
Database engine construction shared by all repositories.

For SQLite (the default) every connection is configured with:

* ``journal_mode=WAL``: readers don't block the writer, so the API server and a
  separately-running ``livemodels worker`` can share one database file.
* ``busy_timeout``: wait for a lock instead of failing immediately with
  "database is locked".

Schema versioning: :data:`SCHEMA_VERSION` is recorded in ``training_state``
under ``schema_version`` by ``livemodels init`` and reported by
``livemodels doctor``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

SCHEMA_VERSION = 2
SQLITE_BUSY_TIMEOUT_MS = 10_000

# Every engine we create, so short-lived processes (the CLI) can dispose leftovers:
# an undisposed aiosqlite connection keeps a non-daemon thread alive and the
# process never exits.
_ENGINES: set[AsyncEngine] = set()


def is_sqlite(url: str) -> bool:
    return make_url(url).get_backend_name() == "sqlite"


def sqlite_path(url: str) -> Path | None:
    """Filesystem path of a SQLite URL (None for in-memory or non-SQLite)."""
    parsed = make_url(url)
    if (
        parsed.get_backend_name() != "sqlite"
        or not parsed.database
        or parsed.database == ":memory:"
    ):
        return None
    return Path(parsed.database)


def create_engine(url: str, **kwargs: Any) -> AsyncEngine:
    """Create an async engine with LiveModels' connection defaults."""
    path = sqlite_path(url)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(url, echo=False, **kwargs)
    _ENGINES.add(engine)
    if is_sqlite(url):

        @event.listens_for(engine.sync_engine, "connect")
        def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            try:
                if path is not None:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
            finally:
                cursor.close()

    return engine


async def dispose_all_engines() -> None:
    """Dispose every engine created by :func:`create_engine` (idempotent)."""
    while _ENGINES:
        await _ENGINES.pop().dispose()


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
